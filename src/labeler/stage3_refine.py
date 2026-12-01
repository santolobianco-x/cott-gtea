import json
import re
import time

import requests

from src.config import (
    API_URL, FPS, FRAMES_DIR, IMAGE_SIDE, MODEL_NAME, OUTPUTS_DIR,
    S3_MAX_FRAMES, S3_MAX_TOKENS, S3_PADDING, S3_PAUSE, S3_TEMPERATURE, S3_TIMEOUT,
)
from src.labeler.stage1_transitions import encode_image   # stessa codifica delle immagini dello Stage 1


"""
Stage 3: Action Refinement
    -> Lo Stage 2 propone azioni ricavate solo dal testo, quindi con
        confini approssimativi. 
        Per ogni azione proposta si torna a guardare il video:
            * chiedendo inizio e fine precisi;
            * rifinendo la risposta acquisita dallo stage 2;
            * chiedendo la confidenza della risposta.
"""


PROMPT_VERSION = "stage3_conf_v2"


SYSTEM_PROMPT = """You are an expert video analyzer, specialized in detecting **specific physical interactions**.
Given {nframes} consecutive frames from a {duration}-second video segment, your task is to:
1. Precisely localize the **start** and **end** of the most prominent physical interaction using the exact timestamps provided with the frames.
2. Provide a refined and concrete description.
3. Assign a confidence score (0-1) that the interaction is really visible in the frames.

You will be given an initial hypothesized interaction: "{description}".
WARNING: This hypothesis may be inaccurate. Always rely on the actual visual evidence.

### Key Instructions
1. Do NOT label the entire segment as the action. The segment contains padding; find the exact timestamps where the action begins and ends.
2. Never use Double Quotation Marks or Single Quotation Marks inside the description.
3. Each description must contain exactly ONE concrete low-level verb (e.g., grasp, put into, take out, open, close, pour, stir).
4. The confidence must be a number between 0 and 1. Use a LOW value if the hands are not clearly interacting with an object or if no interaction is visible.
5. Return ONLY a fenced JSON code block starting with ```json and ending with ```.
6. The description string MUST begin with <start> and end with <end>.

```json
{
"start": <start time>,
"end": <end time>,
"description": "<start><refined action description><end>",
"confidence": <confidence between 0 and 1>
}
```"""



def padded_region(action):
    """
    Allarga l'azione dello Stage 2 di S3_PADDING secondi per lato.
    Il margine permette al modello di spostare i confini anche un po' fuori dall'ipotesi.
    """

    padded_start = max(0.0, action["start_time"] - S3_PADDING) # evita di scendere sotto lo zero
    padded_end = action["end_time"] + S3_PADDING
    return padded_start, padded_end


def select_frames(frames_dir, padded_start, padded_end):

    """Frame della regione come lista di (indice, percorso).
    """

    first, last = int(padded_start * FPS), int(padded_end * FPS)
    frames = []
    for idx in range(first, last + 1):
        path = frames_dir / f"frame_{idx:05d}.jpg"
        if path.exists():   
            frames.append((idx, path))

    if not frames:
        raise ValueError("Nessun frame trovato per questo intervallo.")

    if len(frames) > S3_MAX_FRAMES:     
        step = len(frames) / S3_MAX_FRAMES
        frames = [frames[int(i * step)] for i in range(S3_MAX_FRAMES)]
    return frames



def build_messages(action, frames, duration, max_side):
    """
    Prepara la richiesta da mandare al modello per una singola azione. I
    n pratica impacchetta due cose: le istruzioni, con dentro l'ipotesi dello Stage 2,
    e i Frame.
    """

    sys_prompt = (
        SYSTEM_PROMPT.replace("{nframes}", str(len(frames)))
        .replace("{duration}", str(duration))
        .replace("{description}", action["action_label"])
    )
    content = []
    for idx, path in frames:
        content.append({"type": "text", "text": f"Timestamp {idx / FPS:.1f}s:"})
        content.append({"type": "image_url", "image_url": {"url": encode_image(path, max_side)}})
    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": content},
    ]


def call_model(messages):
    """Invia la richiesta al server e restituisce il testo della risposta."""
    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "temperature": S3_TEMPERATURE,
        "max_tokens": S3_MAX_TOKENS,
    }
    response = requests.post(API_URL, json=payload, timeout=S3_TIMEOUT)
    if not response.ok:
        print(f"\n[Dettaglio Server {response.status_code}] {response.text[:500]}")
        response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


def extract_json(raw_text):
    """Estrae il JSON dalla risposta, tollerando gli errori tipici dei modelli piccoli."""

    text = re.sub(r"```json\s*", "", raw_text)
    text = re.sub(r"```\s*", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("JSON non trovato nella risposta.")
    json_str = re.sub(r",\s*([\]}])", r"\1", text[start : end + 1])
    return json.loads(json_str)


def parse_ts(val):
    """Timestamp -> float."""
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        try:
            return float(val.strip().rstrip("sS").strip())
        except ValueError:
            return None
    return None


def parse_confidence(val):
    """Confidenza -> float in [0, 1]."""
    if isinstance(val, str):
        val = val.strip().rstrip("%")
        try:
            val = float(val)
        except ValueError:
            return None
    if not isinstance(val, (int, float)):
        return None
    val = float(val)
    if 1.0 < val <= 100.0: # caso risposta in percentuale
        val /= 100.0
    return val if 0.0 <= val <= 1.0 else None


def build_refined(action, raw_text, padded_start, padded_end):
    """Azione rifinita a partire dalla risposta del modello.
    I tempi sono accettati solo se stanno dentro la regione mostrata e inizio < fine;
    altrimenti si tengono quelli dello Stage 2."""

    parsed = extract_json(raw_text)
    s = parse_ts(parsed.get("start"))
    e = parse_ts(parsed.get("end"))
    confidence = parse_confidence(parsed.get("confidence"))
    desc = re.sub(r"</?(start|end)>", "", str(parsed.get("description", ""))).strip()

    valid_time = s is not None and e is not None and padded_start <= s < e <= padded_end
    if valid_time:
        refined_ok = True
    else:
        print(
            f"  [Avviso] Timestamp non validi ({parsed.get('start')} - {parsed.get('end')}) "
            f"fuori da [{padded_start}, {padded_end}]. Fallback a Stage 2."
        )
        s, e, refined_ok = action["start_time"], action["end_time"], False

    if not desc or "<refined" in desc.lower():  
        # il modello ha copiato il segnaposto del prompt
        desc = action["action_label"]

    return {
        "action_id": action["action_id"],
        "start_time": float(s),
        "end_time": float(e),
        "description": desc,
        "confidence": confidence,
        "refined": refined_ok,
        "raw_stage2_label": action["action_label"],
        "prompt_version": PROMPT_VERSION,
    }


def fallback_result(action):
    """Azione dello Stage 2 invariata: si usa quando la rifinitura va in errore."""
    return {
        "action_id": action["action_id"],
        "start_time": action["start_time"],
        "end_time": action["end_time"],
        "description": action["action_label"],
        "confidence": None,
        "refined": False,
        "raw_stage2_label": action["action_label"],
        "prompt_version": PROMPT_VERSION,
    }



def process_action(action, frames_dir, raw_dir, max_side):
    """La funzione che rifinisce una singola azione. 
    Non fa calcoli suoi: chiama in ordine le funzioni viste prima, 
    ognuna con un compito preciso."""
    padded_start, padded_end = padded_region(action)
    frames = select_frames(frames_dir, padded_start, padded_end)
    duration = round(padded_end - padded_start, 2)

    raw_text = call_model(build_messages(action, frames, duration, max_side))
    (raw_dir / f"action_{action['action_id']:03d}.txt").write_text(raw_text, encoding="utf-8")
    return build_refined(action, raw_text, padded_start, padded_end)



def save_json(path, data):
    """Scrittura atomica: se il processo si interrompe,
    il file resta quello vecchio e completo, mai troncato a meta'."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=4, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def load_existing(output_file, force):
    """Azioni gia' rifinite con la versione di prompt corrente.
    Se il file contiene risultati di una versione diversa, ne salva prima un backup, 
    così i vecchi risultati non vanno persi."""

    if force or not output_file.exists():
        return {}

    items = json.loads(output_file.read_text(encoding="utf-8"))
    current = {it["action_id"]: it for it in items if it.get("prompt_version") == PROMPT_VERSION}

    if len(current) < len(items):
        old_versions = {it.get("prompt_version", "v1") for it in items} - {PROMPT_VERSION}
        tag = "_".join(sorted(str(v) for v in old_versions))
        backup = output_file.with_name(f"refined_actions_{tag}.json")
        if not backup.exists():
            backup.write_text(json.dumps(items, indent=4, ensure_ascii=False), encoding="utf-8")
            print(f"Backup dei risultati della versione precedente: {backup.name}")
    return current



def run(video_id, image_side=IMAGE_SIDE, force=False):
    """Esegue lo Stage 3 su un video. 
    Le azioni gia' rifinite vengono saltate(se force != true)."""

    # caricamento dei file
    input_file = OUTPUTS_DIR / video_id / "stage2" / "action_grouping_stage2.json"
    frames_dir = FRAMES_DIR / video_id
    output_dir = OUTPUTS_DIR / video_id / "stage3"
    raw_dir = output_dir / "raw_responses"
    output_file = output_dir / "refined_actions.json"
    raw_dir.mkdir(parents=True, exist_ok=True)


    if not input_file.exists():
        raise FileNotFoundError(f"File JSON di input non trovato: {input_file}")
    actions = json.loads(input_file.read_text(encoding="utf-8"))["actions"]
    refined_map = load_existing(output_file, force)   # action_id -> azione rifinita

    print("\n" + "=" * 55)
    print(f"STAGE 3 - ACTION REFINEMENT ({PROMPT_VERSION})")
    print("=" * 55)
    print(f"Azioni totali: {len(actions)} | Gia' elaborate con questa versione: {len(refined_map)}")

    for idx, act in enumerate(actions, 1):
        aid = act["action_id"]
        if aid in refined_map:
            continue

        print(
            f"[{idx}/{len(actions)}] Rifinitura azione {aid}: "
            f"'{act['action_label']}' ({act['start_time']}s - {act['end_time']}s)"
        )
        try:
            refined = process_action(act, frames_dir, raw_dir, image_side)
            conf = refined["confidence"]
            conf_str = f"{conf:.2f}" if conf is not None else "n/d"
            print(f"  {'OK' if refined['refined'] else 'FALLBACK'}: "
                  f"{refined['start_time']}s - {refined['end_time']}s | "
                  f"'{refined['description']}' | conf={conf_str}")
        except Exception as e:
            # anche in caso di server spento si finisce qui
            print(f"  ERRORE ({e}) -> Fallback ai confini dello Stage 2.")
            refined = fallback_result(act)
        refined_map[aid] = refined


        save_json(output_file, [refined_map[k] for k in sorted(refined_map)])
        time.sleep(S3_PAUSE)

    # salvataggio finale: tiene solo le azioni che esistono ancora nello Stage 2
    valid_ids = {a["action_id"] for a in actions}
    ordered = [refined_map[k] for k in sorted(refined_map) if k in valid_ids]
    save_json(output_file, ordered)

    n_conf = sum(1 for a in ordered if a.get("confidence") is not None)
    print("\n" + "=" * 55)
    print(f"STAGE 3 COMPLETATO: {len(ordered)} azioni salvate in {output_file}")
    print(f"Azioni con confidenza valida: {n_conf}/{len(ordered)}")
    print("=" * 55)