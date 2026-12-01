import json

from src.config import DEDUP_MIN_CONF, DEDUP_STRATEGY, DEDUP_TIOU, OUTPUTS_DIR
from src.evaluation.metrics import compute_tiou


"""
Post-processing delle predizioni dello Stage 3: filtro per confidenza e rimozione dei duplicati.
    --> E' una modifica aggiunta dopo l'analisi degli errori, che ha mostrato come lo Stage 3
    faccia convergere proposte vicine dello Stage 2 sulla stessa azione (duplicati).

    Passi (vedi dedup_actions):
    * filtro per confidenza: si scartano le predizioni con confidenza < DEDUP_MIN_CONF.
    * raggruppamento: due predizioni sono duplicate se il loro tIoU e' >= DEDUP_TIOU.
    * ogni gruppo diventa UNA predizione, secondo DEDUP_STRATEGY:
       - "keep"  : tiene la predizione migliore del gruppo, come la Non-Maximum Suppression
                   (confidenza piu' alta, poi rifinita con successo, poi la piu' lunga)  [default]
       - "mean"  : inizio e fine = media dei confini del gruppo
       - "union" : dall'inizio piu' precoce alla fine piu' tarda
"""


STRATEGIES = ("mean", "union", "keep")

INPUT_NAME = "refined_actions.json"
OUTPUT_NAME = "refined_actions_dedup.json"



def segment(action):
    """(inizio, fine) di un'azione, in secondi."""
    return float(action["start_time"]), float(action["end_time"])


def confidence_of(action):
    """Confidenza come float, oppure None se assente"""
    c = action.get("confidence")
    return float(c) if isinstance(c, (int, float)) else None


def rank_key(action):
    """Chiave di preferenza dentro un gruppo (si prende il massimo):
        * confidenza piu' alta (senza confidenza conta come -1, cioe' ultima);
        * a parità, rifinita con successo dallo Stage 3 (refined=True) prima del fallback;
        * a parità', la piu' lunga."""
    
    conf = confidence_of(action)
    start, end = segment(action)
    return (
        conf if conf is not None else -1.0,
        bool(action.get("refined", True)),
        end - start,
    )



def filter_by_confidence(actions, min_conf):
    """Scarta le azioni con confidenza < min_conf; quelle senza confidenza restano.
    Con min_conf <= 0 non scarta niente."""

    if min_conf <= 0:
        return actions
    return [a for a in actions if confidence_of(a) is None or confidence_of(a) >= min_conf]


def cluster_duplicates(actions, thr):
    """Raggruppa le azioni duplicate.
    Le azioni vengono visitate in ordine di inizio; ognuna entra nel PRIMO gruppo che
    contiene almeno un membro con tIoU >= thr, altrimenti apre un gruppo nuovo.
    Basta somigliare a UN membro: A~B e B~C mettono A, B, C insieme anche se A e C
    non si sovrappongono abbastanza (catena)."""

    actions = sorted(actions, key=segment)
    clusters = [] # lista di liste, liste che contengono i gruppi che a loro volta contengono le azioni
    for act in actions:
        seg = segment(act)
        target = next(
            (cluster for cluster in clusters
             if any(compute_tiou(seg, segment(m)) >= thr for m in cluster)),
            None,
        )
        if target is None:
            clusters.append([act])
        else:
            target.append(act)
    return clusters



def collapse(cluster, strategy):
    """Sostituisce un gruppo con una sola predizione.
    Descrizione, confidenza e altri campi vengono sempre dalla migliore del gruppo
    (rank_key); la strategia decide solo inizio e fine. "merged_from" elenca gli
    action_id dello Stage 3 confluiti, per poter risalire all'origine."""

    if len(cluster) == 1: # nessun duplicato
        return {**cluster[0], "merged_from": [cluster[0]["action_id"]]}

    starts = [float(a["start_time"]) for a in cluster]
    ends = [float(a["end_time"]) for a in cluster]
    rep = max(cluster, key=rank_key) # rappresentante del gruppo

    if strategy == "mean":
        start, end = sum(starts) / len(starts), sum(ends) / len(ends)
    elif strategy == "union":
        start, end = min(starts), max(ends)
    elif strategy == "keep":
        start, end = segment(rep)
    else:
        raise ValueError(f"Strategia sconosciuta: {strategy} (ammesse: {STRATEGIES})")

    return {
        **rep,
        "start_time": round(start, 3),
        "end_time": round(end, 3),
        "merged_from": [a["action_id"] for a in cluster],
    }


def dedup_actions(actions, thr=DEDUP_TIOU, strategy=DEDUP_STRATEGY, min_conf=DEDUP_MIN_CONF):
    """
    È la funzione centrale del modulo. 
    Non fa calcoli suoi: mette in fila i passaggi visti finora, 
    cioè filtro, raggruppamento e collasso, e alla fine riordina e rinumera.
    """

    # action_id serve a "merged_from": se un'azione non ce l'ha, si usa la sua posizione
    actions = [{"action_id": i, **a} for i, a in enumerate(actions)]
    actions = filter_by_confidence(actions, min_conf)

    merged = [collapse(c, strategy) for c in cluster_duplicates(actions, thr)]
    merged.sort(key=lambda a: (a["start_time"], a["end_time"]))
    for idx, act in enumerate(merged):
        act["action_id"] = idx
    return merged



def run(video_id, thr=DEDUP_TIOU, strategy=DEDUP_STRATEGY, min_conf=DEDUP_MIN_CONF, verbose=True):
    """Deduplica l'output dello Stage 3 di un video. ù
    Restituisce None se lo Stage 3 manca."""
    stage3_dir = OUTPUTS_DIR / video_id / "stage3"
    input_file = stage3_dir / INPUT_NAME
    if not input_file.exists():
        if verbose:
            print(f"[Dedup] File non trovato: {input_file}")
        return None

    actions = json.loads(input_file.read_text(encoding="utf-8"))
    deduped = dedup_actions(actions, thr, strategy, min_conf)

    # i parametri vengono salvati con il risultato: si sa sempre con quali soglie e' stato ottenuto
    output = {
        "video_id": video_id,
        "dedup_tiou": thr,
        "dedup_strategy": strategy,
        "min_conf": min_conf,
        "n_before": len(actions),
        "n_after": len(deduped),
        "actions": deduped,
    }
    (stage3_dir / OUTPUT_NAME).write_text(json.dumps(output, indent=4, ensure_ascii=False), encoding="utf-8")

    if verbose:
        print(f"[Dedup] {video_id}: {len(actions)} -> {len(deduped)} azioni "
              f"(conf>={min_conf}, tIoU>={thr}, strategia={strategy})")
    return output