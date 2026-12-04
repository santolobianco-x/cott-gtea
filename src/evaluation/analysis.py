"""
Analisi degli errori delle predizioni CoTT-Labeler su GTEA.

Non chiama il modello: legge gli output gia' presenti in outputs/ e li confronta
con il ground truth per capire perchè le predizioni sbagliano.

Analisi prodotte:
  1. Statistiche di granularita': numero di segmenti, durata, copertura del video.
  2. Errori di localizzazione: di quanto sbagliano inizio e fine le predizioni.
  3. Categorie di falsi positivi (predizioni non accoppiate a tIoU=0.5):
       - duplicate      : si sovrappone a un'azione GT gia' trovata da un'altra predizione
       - localization   : si sovrappone a un'azione GT ma con tIoU < 0.5
       - background     : non si sovrappone (quasi) a nessuna azione GT
  4. Categorie di falsi negativi:
       - fragmented     : coperta da 2+ predizioni ergo azione spezzata
       - partial        : coperta da una predizione con tIoU < 0.5
       - missed         : nessuna predizione si sovrappone
  5. Frammentazione: predizioni adiacenti con etichetta simile (stessa azione spezzata).
  6. Calibrazione della confidenza dello Stage 3: la confidenza
     dichiarata dal modello distingue davvero le predizioni corrette da quelle sbagliate?
"""

import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.config import FPS, FRAMES_DIR, GT_DIR, OUTPUTS_DIR, RESULTS_DIR
from src.evaluation.metrics import STAGES, compute_tiou, f1_from_counts, hungarian_f1, load_gtea_gt
from src.utils.io import load_json
from src.utils.parsing import clean_description

TIOU_EVAL = 0.5        
TIOU_TOUCH = 0.1 # sotto questa soglia due segmenti si considerano "non sovrapposti"
MERGE_MAX_GAP = 0.5 #secondi: gap massimo per considerare due predizioni adiacenti
LABEL_SIM_MIN = 0.5


STOPWORDS = {"the", "a", "an", "of", "to", "into", "in", "on", "from", "with", "and", "it"}



def load_predictions_with_labels(json_path: Path):
    """Ritorna lista di (start, end, label) ordinata per inizio, oppure None."""

    if not json_path.exists():
        return None
    
    data = load_json(json_path)
    actions = data["actions"] if isinstance(data, dict) else data

    preds = []
    for a in actions:
        # stage 3 usa "description", stage 2 "action_label"
        label = clean_description(a.get("description") or a.get("action_label") or "")
        preds.append((float(a["start_time"]), float(a["end_time"]), label))

    return sorted(preds, key=lambda p: (p[0], p[1]))


def video_duration(video_id: str, gts, preds):
    """Durata del video in secondi."""

    
    frames_dir = FRAMES_DIR / video_id
    n_frames = len(list(frames_dir.glob("*.jpg"))) if frames_dir.exists() else 0
    if n_frames:
        return n_frames / FPS

    # altrimenti stima approssimata: la fine dell'ultimo segmento
    ends = [g[1] for g in gts] + [p[1] for p in preds]
    return max(ends) if ends else 0.0



def label_tokens(label: str):
    """Insieme delle parole significative di un'etichetta."""

    words = re.findall(r"[a-z]+", label.lower())
    return {w for w in words if w not in STOPWORDS}


def label_similarity(a: str, b: str):
    """Similarita' di Jaccard tra due etichette: parole in comune / parole totali (da 0 a 1)."""

    ta, tb = label_tokens(a), label_tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def union_length(segments):
    """Durata totale dell'unione di segmenti."""

    # cur_s, cur_e = inizio e fine del blocco continuo che si sta costruendo
    total, cur_s, cur_e = 0.0, None, None
    for s, e in sorted((s, e) for s, e, *_ in segments):

        # il segmento inizia dopo la fine del blocco: il blocco e' finito, si somma e se ne apre uno nuovo
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e

        # altrimenti si sovrappone: il blocco si allunga (se serve)
        else:
            cur_e = max(cur_e, e)

    # l'ultimo blocco rimasto aperto
    if cur_e is not None:
        total += cur_e - cur_s
    return total


def iou_matrix(preds, gts):
    """Matrice n_pred x n_gt delle tIoU (vuota se manca uno dei due)."""

    return np.array([[compute_tiou(p[:2], g) for g in gts] for p in preds]) if preds and gts else np.zeros((len(preds), len(gts)))


def merge_similar_adjacent(preds):
    """Unisce predizioni consecutive vicine con etichetta simile."""

    if not preds:
        return []

    merged = [list(preds[0])]
    for s, e, lab in preds[1:]:
        ps, pe, plab = merged[-1]   # l'ultima predizione gia' unita

        # vicina e con etichetta simile: allunga la precedente 
        if s - pe <= MERGE_MAX_GAP and label_similarity(lab, plab) >= LABEL_SIM_MIN:
            merged[-1][1] = max(pe, e)
        else:
            merged.append([s, e, lab])
    return [tuple(m) for m in merged]



def analyze_video(preds, gts, duration):
    """Statistiche e categorie di errore di uno stage su un video."""

    out = {
        "n_pred": len(preds), "n_gt": len(gts),
        "pred_durations": [e - s for s, e, _ in preds],
        "gt_durations": [e - s for s, e in gts],
        "pred_coverage": union_length(preds), "gt_coverage": union_length(gts), "duration": duration,
        "fp": Counter(), "fn": Counter(),
        "start_errors": [], "end_errors": [],
        "fragment_pairs": 0, "adjacent_pairs": 0,
    }

    iou = iou_matrix(preds, gts)

    # --- Matching ungherese (come in evaluate) ---
    # matched_pred[i] = GT abbinato alla predizione i, matched_gt[j] = predizione abbinata al GT j
    matched_pred, matched_gt = {}, {}
    if preds and gts:
        rows, cols = linear_sum_assignment(-iou)
        for r, c in zip(rows, cols):
            if iou[r, c] >= TIOU_EVAL:
                matched_pred[r], matched_gt[c] = c, r

            # errori sui confini per le coppie che "si toccano"
            # (positivo = predizione in ritardo, negativo = in anticipo)
            if iou[r, c] >= TIOU_TOUCH:
                out["start_errors"].append(preds[r][0] - gts[c][0])
                out["end_errors"].append(preds[r][1] - gts[c][1])

    # --- Falsi positivi ---
    for i in range(len(preds)):
        if i in matched_pred:
            continue

        # non tocca nessun GT
        if not gts or iou[i].max() < TIOU_TOUCH:
            out["fp"]["background"] += 1

        # il GT piu' vicino è già stato preso da un'altra predizione
        elif int(iou[i].argmax()) in matched_gt:
            out["fp"]["duplicate"] += 1

        # tocca un GT libero, ma con tIoU sotto soglia
        else:
            out["fp"]["localization"] += 1

    # --- Falsi negativi ---
    for j, (gs, ge) in enumerate(gts):
        if j in matched_gt:
            continue

        # predizioni che cadono per almeno meta' dentro questa azione GT
        inside = [
            i for i, (ps, pe, _) in enumerate(preds)
            if pe > ps and (min(pe, ge) - max(ps, gs)) / (pe - ps) >= 0.5
        ]

        if len(inside) >= 2:
            out["fn"]["fragmented"] += 1
        elif preds and iou[:, j].max() >= TIOU_TOUCH:
            out["fn"]["partial"] += 1
        else:
            out["fn"]["missed"] += 1

    # --- Frammentazione: coppie adiacenti con etichetta simile ---
    # quante volte il modello ha spezzato una sola azione in pezzi
    for (s1, e1, l1), (s2, e2, l2) in zip(preds, preds[1:]):
        if s2 - e1 <= MERGE_MAX_GAP:
            out["adjacent_pairs"] += 1
            if label_similarity(l1, l2) >= LABEL_SIM_MIN:
                out["fragment_pairs"] += 1

    return out



def pct(a, b):
    """a / b in percentuale (0 se b e' 0)."""

    return 100.0 * a / b if b else 0.0


def describe(values):
    """Media, mediana, 10 e 90 percentile di una lista di numeri."""

    if not values:
        return {"mean": 0.0, "median": 0.0, "p10": 0.0, "p90": 0.0}
    v = np.array(values)
    return {"mean": float(v.mean()), "median": float(np.median(v)),
            "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90))}


def summarize_stage(per_video):
    """Unisce le analisi dei singoli video di uno stage."""

    # funzioni di appoggio: somma di un numero, somma dei Counter, unione delle liste
    tot = lambda k: sum(v[k] for v in per_video)
    cat = lambda k: sum((v[k] for v in per_video), Counter())
    allv = lambda k: [x for v in per_video for x in v[k]]

    n_pred, n_gt = tot("n_pred"), tot("n_gt")
    fp, fn = cat("fp"), cat("fn")

    return {
        "n_videos": len(per_video),
        "n_pred": n_pred, "n_gt": n_gt,
        "pred_per_video": n_pred / len(per_video), "gt_per_video": n_gt / len(per_video),
        "pred_duration": describe(allv("pred_durations")),
        "gt_duration": describe(allv("gt_durations")),
        "pred_coverage_pct": pct(tot("pred_coverage"), tot("duration")),
        "gt_coverage_pct": pct(tot("gt_coverage"), tot("duration")),
        "start_error": describe(allv("start_errors")),
        "end_error": describe(allv("end_errors")),
        "start_abs_error_mean": float(np.mean(np.abs(allv("start_errors")))) if allv("start_errors") else 0.0,
        "end_abs_error_mean": float(np.mean(np.abs(allv("end_errors")))) if allv("end_errors") else 0.0,
        "false_positives": dict(fp), "false_negatives": dict(fn),
        "adjacent_pairs": tot("adjacent_pairs"), "fragment_pairs": tot("fragment_pairs"),
    }


def print_stage(label, s, whatif):
    """Stampa le analisi 1-6 di uno stage."""

    print(f"\n{'=' * 72}\n{label}\n{'=' * 72}")

    print("\n1) GRANULARITA'")
    print(f"   Segmenti per video   : pred {s['pred_per_video']:5.1f}   vs  GT {s['gt_per_video']:5.1f}")
    pdur, gdur = s["pred_duration"], s["gt_duration"]
    print(f"   Durata media (s)     : pred {pdur['mean']:5.2f}   vs  GT {gdur['mean']:5.2f}")
    print(f"   Durata mediana (s)   : pred {pdur['median']:5.2f}   vs  GT {gdur['median']:5.2f}")
    print(f"   Durata p10-p90 (s)   : pred {pdur['p10']:.2f}-{pdur['p90']:.2f}   vs  GT {gdur['p10']:.2f}-{gdur['p90']:.2f}")
    print(f"   Copertura del video  : pred {s['pred_coverage_pct']:5.1f}%  vs  GT {s['gt_coverage_pct']:5.1f}%")

    print(f"\n2) ERRORI SUI CONFINI (coppie con tIoU >= {TIOU_TOUCH}; positivo = in ritardo)")
    se, ee = s["start_error"], s["end_error"]
    print(f"   Inizio: medio {se['mean']:+.2f}s  mediano {se['median']:+.2f}s  |errore| medio {s['start_abs_error_mean']:.2f}s")
    print(f"   Fine  : medio {ee['mean']:+.2f}s  mediano {ee['median']:+.2f}s  |errore| medio {s['end_abs_error_mean']:.2f}s")

    fp, fn = s["false_positives"], s["false_negatives"]
    n_fp, n_fn = sum(fp.values()), sum(fn.values())
    print(f"\n3) FALSI POSITIVI a tIoU={TIOU_EVAL}: {n_fp} su {s['n_pred']} predizioni")
    for k, desc in [("background", "nessuna azione GT sotto"), ("localization", "azione GT giusta, confini sbagliati"),
                    ("duplicate", "azione GT gia' trovata da altra predizione")]:
        print(f"   {k:<13}: {fp.get(k, 0):4d}  ({pct(fp.get(k, 0), n_fp):5.1f}%)  {desc}")

    print(f"\n4) FALSI NEGATIVI a tIoU={TIOU_EVAL}: {n_fn} su {s['n_gt']} azioni GT")
    for k, desc in [("fragmented", "spezzata in 2+ predizioni"), ("partial", "trovata ma confini sbagliati"),
                    ("missed", "nessuna predizione")]:
        print(f"   {k:<13}: {fn.get(k, 0):4d}  ({pct(fn.get(k, 0), n_fn):5.1f}%)  {desc}")

    print("\n5) FRAMMENTAZIONE")
    print(f"   Coppie di predizioni adiacenti (gap <= {MERGE_MAX_GAP}s): {s['adjacent_pairs']}")
    print(f"   ...di cui con etichetta simile               : {s['fragment_pairs']} "
          f"({pct(s['fragment_pairs'], s['adjacent_pairs']):.1f}%)")

    print(f"\n6) WHAT-IF: unione predizioni adiacenti con etichetta simile (regola fissa, solo diagnosi)")
    print(f"   Predizioni: {whatif['before']['n_pred']} -> {whatif['after']['n_pred']}")
    print(f"   F1@{TIOU_EVAL}: {whatif['before']['f1']:.1f} -> {whatif['after']['f1']:.1f}  "
          f"(P {whatif['before']['precision']:.1f} -> {whatif['after']['precision']:.1f}, "
          f"R {whatif['before']['recall']:.1f} -> {whatif['after']['recall']:.1f})")


def pooled_f1(pairs):
    """F1 pooled a tIoU=TIOU_EVAL su una lista di coppie, una per video."""

    tp = n_pred = n_gt = 0
    for preds, gts in pairs:

        # p[:2] toglie l'etichetta: hungarian_f1 vuole solo (inizio, fine)
        r = hungarian_f1([p[:2] for p in preds], gts, TIOU_EVAL)
        tp, n_pred, n_gt = tp + r["tp"], n_pred + r["n_pred"], n_gt + r["n_gt"]
    return {**f1_from_counts(tp, n_pred, n_gt), "n_pred": n_pred}



# fasce di confidenza (l'ultima arriva a 1.01 per includere anche 1.0)
CONF_BINS = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)]


def confidence_report(video_ids, rel_path=Path("stage3") / "refined_actions.json"):
    """Per ogni predizione dello Stage 3: confidenza e se e' un TP a tIoU=TIOU_EVAL."""

    records = []
    for vid in video_ids:
        path, gt_path = OUTPUTS_DIR / vid / rel_path, GT_DIR / f"{vid}.txt"
        if not path.exists() or not gt_path.exists():
            continue

        data = load_json(path)
        actions = data["actions"] if isinstance(data, dict) else data
        gts = load_gtea_gt(gt_path)
        segs = [(float(a["start_time"]), float(a["end_time"])) for a in actions]

        # stesso matching ungherese della valutazione: tp_idx = indici delle predizioni corrette
        tp_idx = set()
        if segs and gts:
            iou = np.array([[compute_tiou(p, g) for g in gts] for p in segs])
            rows, cols = linear_sum_assignment(-iou)
            tp_idx = {r for r, c in zip(rows, cols) if iou[r, c] >= TIOU_EVAL}

        for i, a in enumerate(actions):
            c = a.get("confidence")
            records.append((float(c) if isinstance(c, (int, float)) else None, i in tp_idx))
    return records


def print_confidence(records):
    """Stampa la calibrazione della confidenza (analisi 7)."""

    with_conf = [(c, tp) for c, tp in records if c is not None]
    print(f"\n{'=' * 72}\n7) CALIBRAZIONE CONFIDENZA - Stage 3 (tIoU={TIOU_EVAL})\n{'=' * 72}")
    print(f"   Predizioni con confidenza valida: {len(with_conf)}/{len(records)}")
    if not with_conf:
        print("   Nessuna confidenza trovata (Stage 3 eseguito con un prompt senza confidenza).")
        return None

    # confidenza media delle predizioni corrette (TP) e di quelle sbagliate (FP)
    tp_c = [c for c, tp in with_conf if tp]
    fp_c = [c for c, tp in with_conf if not tp]
    print(f"   Confidenza media  TP: {np.mean(tp_c) if tp_c else 0:.2f}   FP: {np.mean(fp_c) if fp_c else 0:.2f}")
    print(f"   Valori distinti usati dal modello: {len(set(round(c, 2) for c, _ in with_conf))}")
    print(f"\n   {'fascia':<11} {'#pred':>6} {'#TP':>5} {'precisione':>11}")

    # precisione per fascia di confidenza
    bins = []
    for lo, hi in CONF_BINS:
        sel = [tp for c, tp in with_conf if lo <= c < hi]
        prec = pct(sum(sel), len(sel))   # sum(sel) = numero di TP (True vale 1)
        bins.append({"range": [lo, min(hi, 1.0)], "n": len(sel), "tp": sum(sel), "precision": prec})
        print(f"   {lo:.1f}-{min(hi, 1.0):.1f}    {len(sel):6d} {sum(sel):5d} {prec:10.1f}%")
    print("   (se la precisione cresce con la confidenza, il filtro --min-conf ha senso)")

    return {"n_with_conf": len(with_conf), "n_total": len(records),
            "mean_conf_tp": float(np.mean(tp_c)) if tp_c else None,
            "mean_conf_fp": float(np.mean(fp_c)) if fp_c else None, "bins": bins}



def run_analysis(video_ids, tag=None):
    """Esegue tutte le analisi sui video indicati e salva il report in results/."""

    tag = tag or "untagged"
    report = {"tag": tag, "params": {
        "tiou_eval": TIOU_EVAL, "tiou_touch": TIOU_TOUCH,
        "merge_max_gap": MERGE_MAX_GAP, "label_sim_min": LABEL_SIM_MIN}}

    print("\n" + "#" * 72)
    print(f"ANALISI ERRORI [{tag}]")
    print("#" * 72)

    for stage, (label, rel_path) in STAGES.items():
        # pairs = (predizioni, GT) per video; merged_pairs = lo stesso dopo l'unione del what-if(unione dei pezzi per verificare se l'F1 cambia)
        per_video, pairs, merged_pairs = [], [], []
        for vid in video_ids:
            gt_path = GT_DIR / f"{vid}.txt"
            preds = load_predictions_with_labels(OUTPUTS_DIR / vid / rel_path)
            if preds is None or not gt_path.exists():
                continue

            gts = load_gtea_gt(gt_path)
            per_video.append(analyze_video(preds, gts, video_duration(vid, gts, preds)))
            pairs.append((preds, gts))
            merged_pairs.append((merge_similar_adjacent(preds), gts))

        if not per_video:
            print(f"\n[{label}] nessun output trovato.")
            continue

        summary = summarize_stage(per_video)
        whatif = {"before": pooled_f1(pairs), "after": pooled_f1(merged_pairs)}
        print_stage(f"{label} - {summary['n_videos']} video", summary, whatif)
        report[stage] = {**summary, "whatif_merge": whatif}

    report["confidence_calibration"] = print_confidence(confidence_report(video_ids))

    # report completo in JSON, con data e ora nel nome
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_file = RESULTS_DIR / f"analysis_{tag}_{stamp}.json"
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nReport salvato in: {out_file}")
    return report