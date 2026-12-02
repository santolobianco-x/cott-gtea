"""
Client unico per il server del modello (API compatibili con OpenAI, es. llama.cpp).

Gestisce SOLO la comunicazione: costruzione del payload, invio, errori HTTP, lettura
della risposta. Cosa chiedere (prompt), come interpretare la risposta (parsing,
validazione) e quante volte riprovare restano negli stage, perche' sono diversi per ognuno.

    stage  --messages-->  ModelClient.chat()  --HTTP POST-->  server
    stage  <--ModelResponse(text, finish_reason, usage)--

Ogni stage crea il suo client con i propri parametri (in src/config.py):

    client = ModelClient(max_tokens=S3_MAX_TOKENS, timeout=S3_TIMEOUT, temperature=S3_TEMPERATURE)
    text = client.chat(messages).text

Formato dei messaggi (OpenAI):
    [{"role": "system", "content": "istruzioni"},
     {"role": "user",   "content": "testo"  oppure  [parti di testo e immagini]}]
"""

from dataclasses import dataclass

import requests

from src.config import API_URL, FPS, MODEL_NAME
from src.utils.images import encode_image

# Errori che indicano un server spento o che non risponde (non una risposta sbagliata).
# Gli stage li usano per FERMARSI invece di registrare un fallback, es.:
#     except SERVER_ERRORS: raise
SERVER_ERRORS = (requests.ConnectionError, requests.Timeout)


@dataclass
class ModelResponse:
    """Risposta del modello."""
    text: str                    # testo generato ("" se vuoto)
    finish_reason: str | None    # "stop" = risposta completa, "length" = troncata da max_tokens
    usage: dict | None           # token usati, se il server li riporta


class ModelClient:
    """Invia richieste al server con parametri fissi (modello, max_tokens, timeout)."""

    def __init__(self, max_tokens, timeout, temperature=None, url=API_URL, model=MODEL_NAME):
        self.max_tokens = max_tokens
        self.timeout = timeout          # secondi massimi di attesa per una risposta
        self.temperature = temperature  # default; si puo' cambiare a ogni chiamata (retry)
        self.url = url
        self.model = model

    def chat(self, messages, temperature=None):
        """Invia i messaggi e restituisce una ModelResponse.

        temperature: se indicata, sostituisce quella del client solo per questa chiamata
        (lo Stage 2 e le baseline riprovano con temperature crescenti).

        Errori:
          - server spento / timeout  -> requests.ConnectionError / requests.Timeout (vedi SERVER_ERRORS)
          - errore HTTP (es. 500)     -> stampa il dettaglio e solleva requests.HTTPError
          - risposta senza "choices"  -> ValueError"""
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": self.max_tokens,
        }
        response = requests.post(self.url, json=payload, timeout=self.timeout)
        if not response.ok:
            print(f"\n[Server {response.status_code}] {response.text[:500]}")
            response.raise_for_status()

        result = response.json()
        if not result.get("choices"):
            raise ValueError(f"Risposta API senza choices: {result}")
        choice = result["choices"][0]                       # si chiede una sola risposta
        return ModelResponse(
            text=choice["message"]["content"] or "",
            finish_reason=choice.get("finish_reason"),
            usage=result.get("usage"),
        )


# =============================================================================
# PARTI DEI MESSAGGI
# =============================================================================
def image_part(path, max_side):
    """Un'immagine come parte di un messaggio (codificata in base64)."""
    return {"type": "image_url", "image_url": {"url": encode_image(path, max_side)}}


def timestamped_frames(frames, max_side):
    """[(indice, percorso), ...] -> "Timestamp X.Xs:" + immagine, per ogni frame.

    Il frame k corrisponde a k / FPS secondi. Con l'etichetta accanto a ogni immagine
    il modello puo' rispondere con tempi reali in secondi (Stage 3 e baseline)."""
    content = []
    for idx, path in frames:
        content.append({"type": "text", "text": f"Timestamp {idx / FPS:.1f}s:"})
        content.append(image_part(path, max_side))
    return content