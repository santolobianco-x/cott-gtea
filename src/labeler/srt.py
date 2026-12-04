"""
Sottotitoli (.srt) per la demo.
    --> Trasforma le azioni rifinite dello Stage 3 in un file di sottotitoli: aprendo il video
    con un player (VLC, mpv, ...) e caricando il .srt, ogni azione compare a schermo
    nell'intervallo in cui il labeler l'ha localizzata. Serve per controllare a occhio
    le predizioni e per la presentazione.
"""
from src.config import OUTPUTS_DIR
from src.utils.io import load_json
from src.utils.parsing import clean_description




def format_timestamp(seconds_float):
    """Secondi -> "HH:MM:SS,mmm"
    I valori negativi diventano 0."""

    total_ms = max(0, round(float(seconds_float) * 1000))# si lavora in millisecondi interi
    hours, rem = divmod(total_ms, 3_600_000) # 1 h = 3 600 000 ms
    minutes, rem = divmod(rem, 60_000) # 1 min = 60 000 ms
    seconds, ms = divmod(rem, 1_000)  # 1 s = 1 000 ms
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{ms:03d}"


def subtitle_text(action):
    """Testo del sottotitolo: descrizione senza i tag <start>/<end>, 
    più [Stage2] se fallback."""

    desc = clean_description(action["description"])
    tag = "" if action.get("refined", True) else " [Stage2]"
    return f"{desc}{tag}"


def run(video_id):
    """Scrive il file dei sottotitoli a partire dall'output dello Stage 3."""
    input_json = OUTPUTS_DIR / video_id / "stage3" / "refined_actions.json"
    output_srt = OUTPUTS_DIR / video_id / f"{video_id}.srt"

    if not input_json.exists():
        raise FileNotFoundError(f"File JSON non trovato: {input_json}")
    actions = load_json(input_json)

    # i player si aspettano i sottotitoli in ordine di tempo
    actions.sort(key=lambda a: (float(a["start_time"]), float(a["end_time"])))

    with open(output_srt, "w", encoding="utf-8") as srt_file:
        for i, action in enumerate(actions, start=1):        # in SRT la numerazione parte da 1
            srt_file.write(f"{i}\n")
            srt_file.write(f"{format_timestamp(action['start_time'])} --> "
                           f"{format_timestamp(action['end_time'])}\n")
            srt_file.write(f"{subtitle_text(action)}\n\n")    # riga vuota = fine del blocco

    print(f"\nSottotitoli salvati in: {output_srt}")