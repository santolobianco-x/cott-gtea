"""
Modello:
  * GRU a 3 layer, hidden 768, LayerNorm tra i layer;
  * testa di actionness;
  * testa di progression.
Il modello e' causale: l'uscita al frame t dipende solo dai frame <= t.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

HIDDEN = 768              # dimensione della "memoria" di ogni GRU
N_LAYERS = 3              # GRU una sopra l'altra
N_BINS = 20               # bin della progression in [0, 1]
SIGMA_FACTOR = 0.75       # sigma della HL-Gauss = 0.75 * larghezza di un bin


class CoTTLite(nn.Module):
    """GRU causale a piu' layer con due teste: actionness (azione si/no) e progression (a che punto)."""

    def __init__(self, in_dim, hidden=HIDDEN, n_layers=N_LAYERS, n_bins=N_BINS, dropout=0.1):
        super().__init__()

        # una GRU per layer: la prima riceve le feature CLIP (in_dim), le altre l'uscita della precedente
        self.grus = nn.ModuleList([nn.GRU(in_dim if i == 0 else hidden, hidden, batch_first=True)
                                   for i in range(n_layers)])
        
        # LayerNorm dopo ogni GRU: tiene i valori in una scala stabile 
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(n_layers)])

        # dropout: durante il training azzera a caso il 10% dei valori, per non imparare a memoria
        self.dropout = nn.Dropout(dropout)

        # teste di uscita: 2 punteggi (no azione / azione) e un punteggio per ogni bin di progression
        self.actionness_head = nn.Linear(hidden, 2)
        self.progression_head = nn.Linear(hidden, n_bins)

        # register_buffer: si salva e si sposta sulla GPU insieme al modello, ma non si addestra
        self.register_buffer("bin_centers", (torch.arange(n_bins) + 0.5) / n_bins)


    def forward(self, x):
        """Passaggio in avanti: feature dei frame -> punteggi delle due teste, frame per frame."""

        # B = finestre nel batch, 
        # L = frame per finestra, 
        # D = numeri per frame
        h = x
        for gru, norm in zip(self.grus, self.norms):
            h, _ = gru(h) # la GRU legge i frame in ordine, solo in avanti (causale)
            h = self.dropout(norm(h))
        return self.actionness_head(h), self.progression_head(h) # [B, L, 2], [B, L, K]


    def decode(self, act_logits, prog_logits):
        """Probabilita' di azione e progression attesa (media sui bin)."""

        # softmax trasforma i punteggi in probabilita'; [..., 1] = probabilita' della classe "azione"
        p_action = act_logits.softmax(-1)[..., 1]

        # progression = media dei centri dei bin, pesata con le probabilita' dei bin
        progression = (prog_logits.softmax(-1) * self.bin_centers).sum(-1)

        return p_action, progression



def hl_gauss_targets(progression, n_bins=N_BINS, sigma_factor=SIGMA_FACTOR):
    """Distribuzione target sui bin: gaussiana centrata sul valore vero."""

    # confini dei bin: 0, 0.05, 0.10, ..., 1 (con 20 bin)
    edges = torch.linspace(0.0, 1.0, n_bins + 1, device=progression.device)
    sigma = sigma_factor / n_bins

    # cdf = probabilita' (gaussiana centrata sulla progression vera) di stare sotto ogni confine;
    # la differenza tra due confini consecutivi e' la probabilita' che cade nel bin
    cdf = 0.5 * (1 + torch.erf((edges - progression.unsqueeze(-1)) / (sigma * math.sqrt(2))))
    probs = cdf[..., 1:] - cdf[..., :-1]

    # normalizzazione: la somma sui bin deve fare 1 (la parte fuori da [0, 1] viene redistribuita)
    return probs / probs.sum(-1, keepdim=True).clamp_min(1e-8)


def cott_lite_loss(act_logits, prog_logits, actionness, progression, action_mask, valid_mask):
    """
    Calcola un solo numero che dice quanto la rete sta sbagliando. 
    Durante l'addestramento la rete viene corretta poco alla volta proprio 
    per far scendere questo numero.
    """

    # valid_mask esclude i frame di padding (quelli prima dell'inizio del video)
    ce = F.cross_entropy(act_logits[valid_mask], actionness[valid_mask])

    # la progression conta solo sui frame validi e di azione
    prog_mask = valid_mask & action_mask
    if prog_mask.any():
        # histogram loss: cross-entropy tra la distribuzione gaussiana target e quella predetta sui bin
        target = hl_gauss_targets(progression[prog_mask], prog_logits.shape[-1])
        hl = -(target * F.log_softmax(prog_logits[prog_mask], dim=-1)).sum(-1).mean()
    else:
        # nessun frame di azione nel batch: loss nulla (ma ancora collegata al modello, per backward())
        hl = prog_logits.sum() * 0.0

    # loss totale per l'addestramento + le due parti separate
    return ce + hl, ce.detach(), hl.detach()