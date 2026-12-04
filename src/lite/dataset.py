"""
Dalle pseudo-label ai target per frame.
Sorgenti di label (stesso formato a segmenti [start, end] in secondi):
  - stage3       : pseudo-label del CoTT-Labeler (Stage 3), come nel paper
  - stage3_dedup : Stage 3 + deduplicazione (aggiunta nostra)
  - gt           : ground truth di GTEA
  - grid         : griglia cieca (baseline)
Target per ogni frame k:
  - actionness  : 1 se il centro del frame cade dentro un segmento, altrimenti 0
  - progression : a che punto del segmento si trova il frame (0 = inizio, 1 = fine);
                  definita solo sui frame di azione (sugli altri la loss e' mascherata)
Se due segmenti si sovrappongono, il frame viene assegnato a quello iniziato per ultimo.
"""

import numpy as np

from src.config import FPS, GT_DIR, OUTPUTS_DIR
from src.evaluation.metrics import STAGES, load_gtea_gt
from src.utils.io import load_json


LABEL_SOURCES = {
    "stage3": STAGES["stage3"][1],
    "stage3_dedup": STAGES["stage3_dedup"][1],
    "grid": STAGES["baseline_grid"][1],
    "gt": None,
}



def load_segments(video_id, source):
    """Segmenti [(start, end)] in secondi per il video, dalla sorgente indicata."""

    if source not in LABEL_SOURCES:
        raise ValueError(f"Sorgente sconosciuta: {source}. Scegli tra {list(LABEL_SOURCES)}")

    if source == "gt":
        return load_gtea_gt(GT_DIR / f"{video_id}.txt")

    path = OUTPUTS_DIR / video_id / LABEL_SOURCES[source]
    if not path.exists():
        raise FileNotFoundError(f"Label '{source}' non trovate per {video_id}: {path}")
    data = load_json(path)
    actions = data["actions"] if isinstance(data, dict) else data

    # servono solo inizio e fine: le descrizioni non si usano (valutazione class-agnostic)
    return [(float(a["start_time"]), float(a["end_time"])) for a in actions]


def frame_targets(segments, n_frames, fps=FPS):
    """Ritorna (actionness[T] int, progression[T] float, mask[T] bool)."""

    # istante (in secondi) del centro di ogni frame: 0.25, 0.75, 1.25, ... a 2 fps
    centers = (np.arange(n_frames) + 0.5) / fps
    actionness = np.zeros(n_frames, dtype=np.int64)
    progression = np.zeros(n_frames, dtype=np.float32)

    for start, end in sorted(segments): # i segmenti iniziati dopo sovrascrivono
        if end <= start:
            continue

        # inside = True per i frame il cui centro cade nel segmento
        inside = (centers >= start) & (centers < end)
        actionness[inside] = 1
        # posizione relativa nel segmento: 0 all'inizio, 1 alla fine
        progression[inside] = np.clip((centers[inside] - start) / (end - start), 0.0, 1.0)

    # mask: la progression conta nella loss solo sui frame di azione
    return actionness, progression, actionness.astype(bool)


def load_video(video_id, source, features_loader):
    """Feature [T, D] + target per un video."""

    # features_loader: funzione che restituisce le feature CLIP del video
    feats = features_loader(video_id)
    a, p, m = frame_targets(load_segments(video_id, source), feats.shape[0])
    return {"video_id": video_id, "features": feats, "actionness": a, "progression": p, "mask": m}


def make_windows(n_frames, history, stride):
    """Inizi delle finestre di training lunghe 'history', una ogni 'stride' frame.
    Le finestre all'inizio del video iniziano prima di 0 e vengono riempite a sinistra
    con zeri (padding), esattamente come avviene in inferenza per i primi frame.
    """

    # fine di ogni finestra: stride, 2*stride, ... fino alla fine del video
    ends = list(range(min(stride, n_frames), n_frames + 1, stride))

    # l'ultima finestra deve arrivare esattamente all'ultimo frame
    if not ends or ends[-1] != n_frames:
        ends.append(n_frames)

    # inizio = fine - history (puo' essere negativo: lo si riempie con il padding)
    return [e - history for e in ends]