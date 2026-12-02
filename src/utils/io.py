"""
Lettura e scrittura dei file JSON del progetto.

save_json scrive in modo ATOMICO: prima su un file temporaneo, poi lo rinomina.
La rinomina e' istantanea, quindi se il programma viene interrotto a meta' il file
resta quello vecchio e completo, mai troncato. Serve perche' gli stage salvano dopo
ogni finestra/blocco/azione per poter riprendere da dove si erano fermati.
"""

import json


def load_json(path):
    """Legge un file JSON (UTF-8)."""
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, data, indent=4):
    """Scrittura atomica di un file JSON (crea la cartella se manca).

    indent: spazi di indentazione. Lo Stage 1 e le baseline usano 2, gli altri 4:
    si mantengono come prima, cosi' i file prodotti restano identici byte per byte."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=indent, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
