"""
Inferenza online (streaming) e conversione in segmenti.

Il video viene processato un frame alla volta: al frame t il modello vede solo gli ultimi
frame, mai il futuro; all'inizio del video la finestra e' riempita
a sinistra con zeri, come nel training. 
Dalle due uscite si costruiscono i segmenti con una regola causale, 
con soglie:
  - INIZIO: quando la probabilita' di azione supera ACT_THR;
  - FINE:   quando la probabilita' di azione scende sotto ACT_THR, oppure quando la
            progression: significa
            che un'azione è finita e ne è iniziata subito un'altra (azioni attaccate).
"""

import time

import torch

from src.config import FPS, OUTPUTS_DIR
from src.utils.io import save_json

ACT_THR = 0.5     
PROG_HIGH = 0.5   
PROG_DROP = 0.3   



def output_path(video_id, source):
    """File delle predizioni: outputs/<video>/lite_<source>/predictions.json."""

    return OUTPUTS_DIR / video_id / f"lite_{source}" / "predictions.json"


@torch.no_grad()
def stream_video(model, features, history, device):
    """Processa le feature [T, D] frame per frame. Ritorna p_action[T], progression[T], secondi."""

    model.eval()   # modalità di uso: dropout spento
    feats = features.to(device)
    p_action, progression = [], []
    t0 = time.perf_counter()

    # finestra delle ultime 'history' feature, all'inizio tutta a zero
    window = torch.zeros(1, history, feats.shape[1], device=device)     # padding a sinistra, come nel training

    for t in range(feats.shape[0]):
        # esce il frame piu' vecchio, entra il frame t: la finestra contiene solo passato e presente
        window = torch.cat([window[:, 1:], feats[t].view(1, 1, -1)], dim=1)  # scorre di un frame
        act, prog = model(window)

        # conta solo l'uscita sull'ultimo frame della finestra, cioe' il frame t
        pa, pr = model.decode(act[:, -1], prog[:, -1])
        p_action.append(float(pa))
        progression.append(float(pr))

    # sulla GPU del Mac i calcoli sono asincroni: si aspetta che finiscano prima di fermare il cronometro
    if device.type == "mps":
        torch.mps.synchronize()
    return p_action, progression, time.perf_counter() - t0


def to_segments(p_action, progression, fps=FPS):
    """Raccoglie i frame in segmenti temporali"""

    # start = frame di inizio dell'azione in corso (None se non ce n'e' una)
    # last_p = progression al frame precedente, per accorgersi delle "cadute"
    segments, start, last_p = [], None, 0.0

    for t, (pa, pr) in enumerate(zip(p_action, progression)):
        active = pa >= ACT_THR

        # nessuna azione in corso: se ne apre una appena l'actionness supera la soglia
        if start is None:
            if active:
                start, last_p = t, pr
            continue

        if not active:                                        # fine per actionness bassa
            segments.append((start / fps, t / fps))
            start = None
        elif last_p > PROG_HIGH and pr < last_p - PROG_DROP:  # fine per caduta di progression
            # l'azione precedente si chiude e ne inizia subito un'altra
            segments.append((start / fps, t / fps))
            start = t
        last_p = pr

    # azione ancora aperta alla fine del video: si chiude sull'ultimo frame
    if start is not None:
        segments.append((start / fps, len(p_action) / fps))
    return segments


def predict_and_save(model, video_id, features, source, history, device, fold):
    """Streaming su un video di test, conversione in segmenti e salvataggio delle predizioni."""

    p_action, progression, seconds = stream_video(model, features, history, device)
    segments = to_segments(p_action, progression)

    out = output_path(video_id, source)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "video_id": video_id, "label_source": source, "test_fold": fold,
        # soglie usate, salvate per sapere con quale regola sono stati ottenuti i segmenti
        "rule": {"act_thr": ACT_THR, "prog_high": PROG_HIGH, "prog_drop": PROG_DROP},
        # velocita': secondi impiegati e frame elaborati al secondo
        "n_frames": len(p_action), "stream_seconds": round(seconds, 4),
        "fps_model": round(len(p_action) / max(seconds, 1e-9), 1),
        # le due curve complete, utili per i grafici
        "curves": {"p_action": [round(x, 4) for x in p_action],
                   "progression": [round(x, 4) for x in progression]},
        # i segmenti nello stesso formato delle altre predizioni, letti da metrics.py
        "actions": [{"action_id": i, "start_time": s, "end_time": e} for i, (s, e) in enumerate(segments)],
    }
    save_json(out, data, indent=1)
    return len(segments), len(p_action), seconds