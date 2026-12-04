"""
Baseline di prompting diretto.
  - slide : il video viene diviso in clip affiancate da WINDOW_SIZE frame a 2 fps. 
            Per ogni clip si chiede al modello di elencare le interazioni con i loro timestamp. 
  - whole : tutti i frame del video in una sola chiamata, chiedendo di elencare tutte
            le interazioni..
  - grid  : controllo cieco: griglia fissa di segmenti lunghi GRID_LEN secondi, uno ogni GRID_PERIOD secondi, 
            senza guardare il video ne' usare il modello.
            Misura quanto F1 si ottiene per puro caso: infatti un metodo che non lo supera, non sta guardando il video.
"""

import json
import re
import time

from src.config import (
    BASE_MAX_TOKENS, BASE_PAUSE, BASE_RETRY_TEMPERATURES, BASE_TIMEOUT, BASE_WINDOW_SIZE,
    FPS, FRAMES_DIR, GRID_LEN, GRID_PERIOD, IMAGE_SIDE, MODEL_NAME, OUTPUTS_DIR,
)
from src.model_client import ModelClient, timestamped_frames
from src.utils.images import frame_number
from src.utils.io import load_json, save_json
from src.utils.parsing import clean_description, parse_ts


PROMPT_VERSION = "baseline_all_v1"

# Un client per modalita': slide e whole hanno limiti diversi (max_tokens, timeout),
# perche' la whole manda TUTTO il video in una richiesta e la risposta e' molto piu' lunga.
CLIENTS = {mode: ModelClient(max_tokens=BASE_MAX_TOKENS[mode], timeout=BASE_TIMEOUT[mode]) for mode in BASE_MAX_TOKENS}

SYSTEM_PROMPT = """You are an expert video analyzer, specialized in detecting **specific physical interactions**.
Given {nframes} consecutive frames from a {duration}-second video segment, your task is to:
1. Provide ALL physical interactions performed by the camera wearer's hands in the given video, in chronological order.
2. For each interaction, precisely localize its **start** and **end** using the exact timestamps provided with the frames.
3. Provide a concrete description for each interaction.

### Key Instructions
1. Do NOT label the entire segment as a single action. List every distinct interaction separately.
2. Never use Double Quotation Marks or Single Quotation Marks inside the descriptions.
3. Each description must contain exactly ONE concrete low-level verb (e.g., grasp, put into, take out, open, close, pour, stir).
4. Interactions must not overlap in time.
5. If no physical interaction is visible, return an empty list.
6. Return ONLY a fenced JSON code block starting with ```json and ending with ```.
7. Each description string MUST begin with <start> and end with <end>.

```json
{
"intervals": [
    {"start": <start time>, "end": <end time>, "description": "<start><action description><end>"},
    <possibly multiple elements>
]
}
```"""



def load_frames(video_id):
    """Frame del video (estratti a FPS), ordinati per numero: frame_00000.jpg, frame_00001.jpg, ..."""
    frames_dir = FRAMES_DIR / video_id
    files = sorted(frames_dir.glob("frame_*.jpg"), key=frame_number)   # ordine numerico, non alfabetico
    if not files:
        raise FileNotFoundError(f"Nessun frame in {frames_dir}: esegui prima l'estrazione dei frame.")
    return files


def parse_intervals(raw_text):
    """Estrae la lista di intervalli dalla risposta."""

    text = re.sub(r"```(?:json)?", "", raw_text).strip()
    text = re.sub(r",\s*([\]}])", r"\1", text)


    data = None
    for opener, closer in (("{", "}"), ("[", "]")):
        s, e = text.find(opener), text.rfind(closer)
        if s != -1 and e > s:
            try:
                data = json.loads(text[s:e + 1])
                break
            except json.JSONDecodeError:
                continue

    if isinstance(data, dict):
        items = data.get("intervals") or data.get("actions") or []
    elif isinstance(data, list):                # direttamente [...]
        items = data
    else:
        # JSON non valido (tipicamente una risposta TRONCATA da max_tokens):
        # si recuperano i singoli oggetti {...} completi, ignorando l'ultimo a metà
        items = []
        for chunk in re.findall(r"\{[^{}]*\}", text):
            try:
                items.append(json.loads(chunk))
            except json.JSONDecodeError:
                continue
        
        if not items and not re.search(r"\[\s*\]", text):
            raise ValueError("Nessun intervallo leggibile nella risposta.")
        
    return [it for it in items if isinstance(it, dict)]


def to_actions(items, t_min, t_max):
    """Converte gli intervalli in azioni valide, limitate all'intervallo [t_min, t_max]."""

    actions = []
    for it in items:
        s, e = parse_ts(it.get("start")), parse_ts(it.get("end"))   
        if s is None or e is None:                  
            continue
        s, e = max(t_min, s), min(t_max, e) # eventuale reinserimento all'interno dei confini
        if e <= s: # durata nulla o negativa scartata
            continue
        desc = clean_description(it.get("description", ""))
        actions.append({"start_time": round(s, 3), "end_time": round(e, 3), "description": desc})
    return actions


def call_model(frame_paths, image_side, mode, temperature):
    """Chiamata al modello"""

    first, last = frame_number(frame_paths[0]), frame_number(frame_paths[-1])
    duration = round((last - first + 1) / FPS, 2)
    sys_prompt = SYSTEM_PROMPT.replace("{nframes}", str(len(frame_paths))).replace("{duration}", str(duration))

    
    content = timestamped_frames([(frame_number(path), path) for path in frame_paths], image_side)


    messages = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": content}]
    response = CLIENTS[mode].chat(messages, temperature=temperature)
    return response.text, response.finish_reason


def process_chunk(frame_paths, image_side, mode, raw_path, t_max=None):
    """Una chiamata al modello su un gruppo di frame ottiene lista di azioni."""
    
    
    t_min = frame_number(frame_paths[0]) / FPS
    if t_max is None:
        t_max = (frame_number(frame_paths[-1]) + 1) / FPS
    last_error = None   # motivo dell'ultimo scarto, da riportare se falliscono tutti i tentativi

    # temperature crescenti se la risposta e' illeggibile si riprova piu' "creativi"
    for attempt, temp in enumerate(BASE_RETRY_TEMPERATURES):
        text, finish = call_model(frame_paths, image_side, mode, temp)

        
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.with_name(f"{raw_path.stem}_try{attempt}.txt").write_text(text, encoding="utf-8")
        try:
            actions = to_actions(parse_intervals(text), t_min, t_max)
            
            if finish == "length":
                print(f"  [Avviso] risposta troncata (max_tokens): recuperate {len(actions)} azioni complete")
            return {"status": "success", "attempts": attempt + 1, "finish_reason": finish, "actions": actions}
        
        except ValueError as err:
            last_error = str(err)
            print(f"  tentativo {attempt + 1} (T={temp}) scartato: {last_error}")

    return {"status": "error", "attempts": len(BASE_RETRY_TEMPERATURES), "error": last_error, "actions": []}


def write_predictions(out_dir, video_id, mode, config, actions):
    """Salva le azioni in predictions.json: ordinate per inizio e numerate da 0, 
    insieme alla config con cui sono state ottenute."""
    actions = sorted(actions, key=lambda a: (a["start_time"], a["end_time"]))
    for i, a in enumerate(actions):
        a["action_id"] = i
    save_json(out_dir / "predictions.json",
              {"video_id": video_id, "baseline": mode, "config": config, "actions": actions}, indent=2)


def run_slide(video_id, force=False, image_side=IMAGE_SIDE):
    """
    Baseline sliding-window: una chiamata per ogni clip da BASE_WINDOW_SIZE frame.
    Riprende dalle clip mancanti o fallite(se force True != False)
    """

    out_dir = OUTPUTS_DIR / video_id / "baseline_slide"
    windows_file = out_dir / "windows.json"

    config = {"prompt_version": PROMPT_VERSION, "model": MODEL_NAME, "window_size": BASE_WINDOW_SIZE,
              "stride": BASE_WINDOW_SIZE, "fps": FPS, "image_side": image_side}

    frames = load_frames(video_id)
    
    # clip affiancate senza sovrapposizione; l'ultima puo' essere piu' corta (min 2 frame)
    chunks = [frames[i:i + BASE_WINDOW_SIZE] for i in range(0, len(frames), BASE_WINDOW_SIZE)]
    chunks = [c for c in chunks if len(c) >= 2]


    
    results = {}
    if not force and windows_file.exists():
        saved = load_json(windows_file)
        if saved.get("config") == config:
            results = {w["window_id"]: w for w in saved["windows"] if w["status"] == "success"}

    
    print(f"\n[Baseline slide] {video_id}: {len(chunks)} clip | gia' fatte: {len(results)}")
    
    
    for wid, chunk in enumerate(chunks):
        if wid in results:
            continue
        print(f"  clip {wid + 1}/{len(chunks)} ({frame_number(chunk[0]) / FPS:.1f}s - "
              f"{(frame_number(chunk[-1]) + 1) / FPS:.1f}s)")
        
        try:
            res = process_chunk(chunk, image_side, "slide", out_dir / "raw_responses" / f"window_{wid:03d}")
        except Exception as err:
            res = {"status": "error", "error": f"{type(err).__name__}: {err}", "actions": []}
            print(f"  ERRORE: {res['error']}")
        results[wid] = {"window_id": wid, **res}

        save_json(windows_file, {"config": config, "windows": [results[k] for k in sorted(results)]}, indent=2)
        time.sleep(BASE_PAUSE)

    
    failed = [k for k, w in results.items() if w["status"] != "success"]
    all_actions = [a for k in sorted(results) for a in results[k]["actions"]]
    write_predictions(out_dir, video_id, "slide", config, all_actions)
    print(f"[Baseline slide] {video_id}: {len(all_actions)} azioni | clip fallite: {failed}")



def run_whole(video_id, force=False, image_side=IMAGE_SIDE, fps=FPS):
    """
    Baseline whole-video: TUTTI i frame (a fps ridotti) in una sola chiamata.
    Salta il video se e' gia' stato fatto con gli stessi parametri (tranne se force=True)."""

    out_dir = OUTPUTS_DIR / video_id / "baseline_whole"
    pred_file = out_dir / "predictions.json"
    config = {"prompt_version": PROMPT_VERSION, "model": MODEL_NAME, "fps": fps, "image_side": image_side}

    if not force and pred_file.exists():
        saved = load_json(pred_file)
        if saved.get("config") == config and saved.get("status") == "success":
            print(f"[Baseline whole] {video_id}: gia' fatto, salto.")
            return

    frames = load_frames(video_id)
    step = max(1, round(FPS / fps))
    selected = frames[::step]
    print(f"\n[Baseline whole] {video_id}: {len(selected)} frame in una sola chiamata "
          f"({fps} fps, lato {image_side}px)")

    
    t_max = (frame_number(frames[-1]) + 1) / FPS # fine reale del video

    try:
        res = process_chunk(selected, image_side, "whole", out_dir / "raw_responses" / "whole", t_max=t_max)
    except Exception as err:
        res = {"status": "error", "error": f"{type(err).__name__}: {err}", "actions": []}
        print(f"  ERRORE: {res['error']}")

    
    write_predictions(out_dir, video_id, "whole", config, res["actions"])
    data = load_json(pred_file)
    data["status"] = res["status"]
    data["error"] = res.get("error")
    save_json(pred_file, data, indent=2)
    print(f"[Baseline whole] {video_id}: {len(res['actions'])} azioni ({res['status']})")




def run_grid(video_id, seg_len=GRID_LEN, period=GRID_PERIOD):
    """
    Griglia cieca: un segmento da seg_len secondi ogni period secondi, per tutto il video.
    Es. 2 s ogni 3 s:  [0-2] [3-5] [6-8] (etichetta "grid", nessuna chiamata al modello)."""
    out_dir = OUTPUTS_DIR / video_id / "baseline_grid"
    duration = len(load_frames(video_id)) / FPS      # unica informazione usata: la durata
    actions, t = [], 0.0
    while t < duration:
        end = min(t + seg_len, duration) # l'ultimo segmento viene tagliato alla fine del video
        if end > t:
            actions.append({"start_time": round(t, 3), "end_time": round(end, 3), "description": "grid"})
        t += period
    config = {"seg_len": seg_len, "period": period}
    write_predictions(out_dir, video_id, "grid", config, actions)
    print(f"[Baseline grid] {video_id}: {len(actions)} segmenti da {seg_len}s ogni {period}s")


def run(video_id, mode, force=False, image_side=IMAGE_SIDE, whole_fps=FPS,
        grid_len=GRID_LEN, grid_period=GRID_PERIOD):
    """Punto di ingresso usato da main.py: esegue la baseline indicata da mode su un video."""

    if mode == "grid":
        run_grid(video_id, seg_len=grid_len, period=grid_period)
    elif mode == "slide":
        run_slide(video_id, force=force, image_side=image_side)
    elif mode == "whole":
        run_whole(video_id, force=force, image_side=image_side, fps=whole_fps)
    else:
        raise ValueError(f"Baseline sconosciuta: {mode}")