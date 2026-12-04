"""
Valutazione su GTEA (Hungarian F1 a diverse soglie di tIoU).

Riporta due tipi di metrica:
  - pooled (micro): TP, n_pred e n_gt sommati su tutti i video, poi F1.
  - mean (macro):   media degli F1 calcolati video per video.

Ogni valutazione viene salvata in CSV, cosi' ogni esperimento diventa una riga
della tabella dei risultati.
"""

import csv                                       
import json                                      
import re                                        
from datetime import datetime                    
from pathlib import Path                         

import numpy as np
from scipy.optimize import linear_sum_assignment  

from src.config import GT_DIR, GTEA_FPS, OUTPUTS_DIR, RESULTS_DIR

# Soglie di tIoU a cui si calcola l'F1
THRESHOLDS = (0.3, 0.5, 0.7)


STAGES = {
    
    "stage2": ("Stage 2 (Grouping)", Path("stage2") / "action_grouping_stage2.json"),
    "stage3": ("Stage 3 (Refined)", Path("stage3") / "refined_actions.json"),
    "stage3_dedup": ("Stage 3 + Conf/Dedup (aggiunta)", Path("stage3") / "refined_actions_dedup.json"),

    
    "baseline_slide": ("Baseline sliding-window", Path("baseline_slide") / "predictions.json"),
    "baseline_whole": ("Baseline whole-video", Path("baseline_whole") / "predictions.json"),
    "baseline_grid": ("Controllo cieco: griglia fissa", Path("baseline_grid") / "predictions.json"),

    
    "lite_stage3": ("CoTT-Lite (label: Stage 3)", Path("lite_stage3") / "predictions.json"),
    "lite_stage3_dedup": ("CoTT-Lite (label: Stage 3 + Dedup)", Path("lite_stage3_dedup") / "predictions.json"),
    "lite_gt": ("CoTT-Lite (label: GT, limite sup.)", Path("lite_gt") / "predictions.json"),
    "lite_grid": ("CoTT-Lite (label: griglia, caso)", Path("lite_grid") / "predictions.json"),
}

# Cattura SOLO le azioni: <verb><noun1, noun2> (start-end)
ACTION_LINE_RE = re.compile(r"^<[^>]+><[^>]+>\s*\((\d+)-(\d+)\)")



def load_gtea_gt(label_path: Path):
    """Legge il file di label GT di un video"""

    if not label_path.exists():
        raise FileNotFoundError(f"File ground truth non trovato: {label_path}")

    segments = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        match = ACTION_LINE_RE.match(line.strip())
        if match:
            start_frame, end_frame = int(match.group(1)), int(match.group(2))
            segments.append((start_frame / GTEA_FPS, end_frame / GTEA_FPS))
    return segments


def load_predictions(json_path: Path):
    """Legge le predizioni di uno stage: [(inizio_s, fine_s), ...], o None se il file manca."""
    if not json_path.exists():
        return None  
    data = json.loads(json_path.read_text(encoding="utf-8"))
    actions = data["actions"] if isinstance(data, dict) else data

    # per la valutazione class-agnostic servono solo gli istanti di inizio e fine
    return [(float(a["start_time"]), float(a["end_time"])) for a in actions]


def subject_of(video_id: str) -> str:
    """Ricava il soggetto per il leave-one-subject-out"""

    return video_id.split("_")[0]



def compute_tiou(seg_a, seg_b):
    """tIoU (tIoU --> temporal Intersection over Union --> è un numero tra 0 e 1 
    che misura quanto si sovrappongono nel tempo due segmenti) 
    tra due segmenti (inizio, fine)."""

    
    inter = max(0.0, min(seg_a[1], seg_b[1]) - max(seg_a[0], seg_b[0]))
    
    union = max(seg_a[1], seg_b[1]) - min(seg_a[0], seg_b[0])

    return inter / union if union > 0 else 0.0


def f1_from_counts(tp, n_pred, n_gt):
    """Precision, recall e F1 (in %) a partire dai conteggi."""
    
    precision = tp / n_pred if n_pred else 0.0   # quante predizioni sono giuste
    recall = tp / n_gt if n_gt else 0.0          # quante azioni GT sono state trovate
    
    # F1 = media armonica di precision e recall (0 se entrambe sono 0)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"f1": f1 * 100, "precision": precision * 100, "recall": recall * 100}


def hungarian_f1(preds, gts, tiou_thresh=0.5):
    """F1 con abbinamento uno-a-uno tra predizioni e GT (algoritmo ungherese)."""

    n_pred, n_gt = len(preds), len(gts)
    tp = 0
    if n_pred and n_gt:
        # matrice n_pred x n_gt: iou[i, j] = tIoU tra la predizione i e l'azione GT j
        iou = np.array([[compute_tiou(p, g) for g in gts] for p in preds])
        # L'algoritmo ungherese trova le coppie (pred, GT) che minimizzano il costo totale:
        # con il segno meno si massimizza invece la tIoU totale.
        # Ogni predizione e ogni GT finiscono in al massimo una coppia.
        rows, cols = linear_sum_assignment(-iou)
        # Una coppia e' un vero positivo solo se la sua tIoU raggiunge la soglia
        tp = int(np.sum(iou[rows, cols] >= tiou_thresh))

    return {**f1_from_counts(tp, n_pred, n_gt), "tp": tp, "n_pred": n_pred, "n_gt": n_gt}



def run(video_id: str, thresholds=THRESHOLDS, verbose=True):
    """
    Valuta tutti gli stage disponibili di un video. Restituisce un dizionario del tipo:
        {"video_id": ..., "n_gt": ..., "stage3": {0.3: {...}, 0.5: {...}, 0.7: {...}}, ...}
    Gli stage senza file di output restano con un dizionario vuoto.
    """
    gts = load_gtea_gt(GT_DIR / f"{video_id}.txt")
    metrics = {"video_id": video_id, "n_gt": len(gts)}

    if verbose:
        print("\n" + "=" * 60)
        print(f"VALUTAZIONE HUNGARIAN F1 - {video_id} (GT actions: {len(gts)})")
        print("=" * 60)

    for key, (label, rel_path) in STAGES.items():
        metrics[key] = {}
        preds = load_predictions(OUTPUTS_DIR / video_id / rel_path)
        if preds is None: # stage non eseguito per questo video
            if verbose:
                print(f"\n[{label}] File non trovato.")
            continue

        if verbose:
            print(f"\n[{label}] Predizioni: {len(preds)}")
        
        for th in thresholds:
            res = hungarian_f1(preds, gts, tiou_thresh=th)
            metrics[key][th] = res
            if verbose:
                print(
                    f"  tIoU={th:.1f} | F1: {res['f1']:5.1f}% | "
                    f"Prec: {res['precision']:5.1f}% | Rec: {res['recall']:5.1f}% "
                    f"(TP={res['tp']}/{res['n_gt']})"
                )
    return metrics



def aggregate(results_list, stage, th):
    """
    Combina i risultati di piu' video per uno stage e una soglia."""

    vals = [r[stage][th] for r in results_list if th in r.get(stage, {})]
    if not vals:
        return None
    
    # Pooled (micro): prima si sommano i conteggi di tutti i video, poi si calcola l'F1
    tp = sum(v["tp"] for v in vals)
    n_pred = sum(v["n_pred"] for v in vals)
    n_gt = sum(v["n_gt"] for v in vals)
    pooled = f1_from_counts(tp, n_pred, n_gt)


    return {
        "n_videos": len(vals),
        "tp": tp, "n_pred": n_pred, "n_gt": n_gt,
        "pooled_f1": pooled["f1"], "pooled_prec": pooled["precision"], "pooled_rec": pooled["recall"],
        # Mean (macro): media delle metriche gia' calcolate video per video
        "mean_f1": float(np.mean([v["f1"] for v in vals])),
        "mean_prec": float(np.mean([v["precision"] for v in vals])),
        "mean_rec": float(np.mean([v["recall"] for v in vals])),
    }


def subsets(results_list):
    """Tutti i video + i 4 split leave-one-subject-out."""

    yield "all", results_list

    # Un sottoinsieme per ogni soggetto presente (S1, S2, ...), in ordine alfabetico
    for s in sorted({subject_of(r["video_id"]) for r in results_list}):
        yield f"test_{s}", [r for r in results_list if subject_of(r["video_id"]) == s]


def summarize_batch(results_list, thresholds=THRESHOLDS, tag=None, save_csv=True):
    """Stampa la tabella riassuntiva e, se richiesto, la salva in CSV."""
    if not results_list:
        return []

    tag = tag or "untagged" # nome dell'esperimento che finisce nel CSV
    rows = []
    print("\n" + "#" * 72)
    print(f"RIEPILOGO [{tag}] su {len(results_list)} video")
    print("#" * 72)

    for stage, (label, _) in STAGES.items():
        if aggregate(results_list, stage, thresholds[0]) is None:
            continue  # nessun output per questo stage/baseline
        print(f"\n[{label}]")

        # intestazione della tabella
        print(f"  {'subset':<9} {'tIoU':>4} | {'pooled F1':>9} {'P':>6} {'R':>6} | {'mean F1':>8} | {'#pred':>6} {'#gt':>5}")

        for subset_name, subset in subsets(results_list):
            for th in thresholds:
                agg = aggregate(subset, stage, th)

                if agg is None:
                    continue
                
                print(
                    f"  {subset_name:<9} {th:>4.1f} | {agg['pooled_f1']:9.1f} {agg['pooled_prec']:6.1f} "
                    f"{agg['pooled_rec']:6.1f} | {agg['mean_f1']:8.1f} | {agg['n_pred']:6d} {agg['n_gt']:5d}"
                )

                rows.append({"tag": tag, "stage": stage, "subset": subset_name, "tiou": th, **agg})

    if save_csv:
        save_results(results_list, rows, tag)
    return rows


def save_results(results_list, summary_rows, tag):
    """Salva il riepilogo e il dettaglio per video."""

    if not summary_rows:
        print("\nNessun risultato da salvare (nessuno stage ha output).")
        return

    
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # riepilogo: una riga per (stage, subset, tIoU), appesa a un unico file cumulativo
    summary_file = RESULTS_DIR / "summary.csv"
    write_header = not summary_file.exists()

    with open(summary_file, "a", newline="", encoding="utf-8") as f:
        fields = ["timestamp", *summary_rows[0].keys()]
        writer = csv.DictWriter(f, fieldnames=fields)

        if write_header:
            writer.writeheader()

        for row in summary_rows:
            # I numeri decimali vengono arrotondati a 2 cifre
            writer.writerow({"timestamp": stamp, **{k: round(v, 2) if isinstance(v, float) else v for k, v in row.items()}})

    # dettaglio per video di questo esperimento
    per_video_file = RESULTS_DIR / f"per_video_{tag}_{stamp}.csv"

    with open(per_video_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["video_id", "stage", "tiou", "f1", "precision", "recall", "tp", "n_pred", "n_gt"])

        for r in results_list:
            for stage in STAGES:
                for th, m in sorted(r.get(stage, {}).items()):
                    writer.writerow([r["video_id"], stage, th, round(m["f1"], 2), round(m["precision"], 2),
                                     round(m["recall"], 2), m["tp"], m["n_pred"], m["n_gt"]])

    print(f"\nRisultati salvati in: {summary_file} e {per_video_file}")



def evaluate_existing(video_ids, tag=None):
    """Valuta gli output gia' presenti in outputs/ per i video indicati."""

    video_ids = [v for v in video_ids if (OUTPUTS_DIR / v).is_dir()]
    if not video_ids:
        print("Nessun output trovato da valutare.")
        return []

    results = [run(v, verbose=len(video_ids) == 1) for v in video_ids]
    if len(results) > 1:
        summarize_batch(results, tag=tag)
    return results