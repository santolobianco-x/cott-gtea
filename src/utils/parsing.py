"""
Lettura delle risposte del modello.

I modelli piccoli non rispettano sempre il formato richiesto: queste funzioni
tollerano gli errori piu' comuni invece di scartare subito la risposta.

    extract_json      : JSON dentro ```json ... ```, con testo attorno o virgole finali
    parse_ts          : 3.5 / "3.5" / "3.5s"      -> 3.5
    parse_confidence  : 0.9 / "0.9" / 90 / "90%"  -> 0.9
    clean_description : "<start>grasp cup<end>"   -> "grasp cup"
"""

import json
import re


def extract_json(raw_text):
    """Estrae l'oggetto JSON dalla risposta, tollerando:
    - il blocco ```json ... ``` attorno al JSON (viene tolto);
    - testo prima o dopo (si prende dalla prima '{' all'ultima '}');
    - virgola prima di una parentesi di chiusura, es. {"a": 1,} (viene tolta)."""
    text = re.sub(r"```json\s*", "", raw_text)
    text = re.sub(r"```\s*", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("JSON non trovato nella risposta.")
    json_str = re.sub(r",\s*([\]}])", r"\1", text[start : end + 1])
    return json.loads(json_str)


def parse_ts(val):
    """Timestamp in secondi come float: accetta 3.5, "3.5" e "3.5s". None se non valido."""
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        try:
            return float(val.strip().rstrip("sS").strip())
        except ValueError:
            return None
    return None


def parse_confidence(val):
    """Confidenza come float in [0, 1]: accetta 0.9, "0.9", 90 e "90%".
    None se assente o fuori scala."""
    if isinstance(val, str):
        val = val.strip().rstrip("%")
        try:
            val = float(val)
        except ValueError:
            return None
    if not isinstance(val, (int, float)):
        return None
    val = float(val)
    if 1.0 < val <= 100.0:                      # risposta in percentuale
        val /= 100.0
    return val if 0.0 <= val <= 1.0 else None


def clean_description(text):
    """Toglie i marcatori <start> e <end> che il prompt chiede attorno alla descrizione,
    e gli spazi ai bordi: "<start>grasp the cup<end>" -> "grasp the cup"."""
    return re.sub(r"</?(start|end)>", "", str(text)).strip()
