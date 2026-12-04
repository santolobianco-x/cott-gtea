"""
Frame e immagini.

    frame_number : dal nome del file al numero del frame ("frame_00012.jpg" -> 12)
    encode_image : immagine -> testo base64, il formato con cui viaggia dentro una richiesta HTTP

Usate dallo Stage 1, dallo Stage 3 e dalle baseline: una sola copia, quindi la
stessa immagine viene sempre codificata nello stesso modo.
"""

import base64
import re

import cv2

from src.config import JPEG_QUALITY


def frame_number(path):
    """Numero del frame ricavato dal nome del file: frame_00012.jpg -> 12.
    Il frame k corrisponde all'istante k / FPS secondi."""
    match = re.search(r"(\d+)", path.stem)
    if not match:
        raise ValueError(f"Nome frame non riconosciuto: {path.name}")
    return int(match.group(1))


def encode_image(image_path, max_side):
    """Rimpicciolisce l'immagine (lato massimo max_side px, senza mai ingrandirla),
    la comprime in JPEG (qualita' JPEG_QUALITY) e la restituisce come data URL base64:
    "data:image/jpeg;base64,/9j/4AAQ..."."""
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Impossibile leggere l'immagine: {image_path}")

    height, width = image.shape[:2]
    scale = min(1.0, max_side / max(height, width))      # <= 1: si rimpicciolisce soltanto
    if scale < 1.0:
        image = cv2.resize(image, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)

    ok, buffer = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
    if not ok:
        raise ValueError(f"Errore nella codifica: {image_path}")
    encoded = base64.b64encode(buffer).decode("utf-8")
    return f"data:image/jpeg;base64,{encoded}"
