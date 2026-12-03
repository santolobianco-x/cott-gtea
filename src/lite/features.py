"""
Estrazione delle feature visive.

Per ogni video legge i frame gia' estratti e calcola un embedding 
per frame con l'encoder visivo di CLIP.

Si utilizza CLIP(nel paper EgoVideo), un modello per immagini singole, 
più leggero e adatto al Mac.
"""

import time

import torch
from PIL import Image
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

from src.config import FEATURES_DIR, FPS, FRAMES_DIR
from src.utils.images import frame_number

DEFAULT_MODEL = "openai/clip-vit-base-patch16" # nome del modello su Hugging Face
BATCH_SIZE = 32                                  # frame elaborati insieme in una passata



def pick_device():
    """Sceglie dove far girare CLIP: 
        - GPU del Mac (mps), 
        - GPU NVIDIA (cuda), 
        - se non ci sono, CPU."""

    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def model_short_name(model_name):
    """Estrae il nome del modello"""

    return model_name.split("/")[-1]


def features_path(video_id, model_name=DEFAULT_MODEL):
    """File .pt(modello pytorch) delle feature di un video: una sottocartella per ogni modello."""

    return FEATURES_DIR / model_short_name(model_name) / f"{video_id}.pt"


def list_frames(video_id):
    """Frame del video ordinati per numero."""

    frames_dir = FRAMES_DIR / video_id
    files = sorted(frames_dir.glob("frame_*.jpg"), key=frame_number)   # ordine numerico, non alfabetico
    if not files:
        raise FileNotFoundError(f"Nessun frame in {frames_dir}: estrai prima i frame con main.py.")
    return files



class FeatureExtractor:
    """Carica CLIP una sola volta e lo riusa per tutti i video."""

    def __init__(self, model_name=DEFAULT_MODEL, batch_size=BATCH_SIZE):
        self.model_name = model_name
        self.batch_size = batch_size
        self.device = pick_device()
        print(f"Carico {model_name} su {self.device} ...")

        # processor: ridimensiona e normalizza le immagini come vuole CLIP
        self.processor = CLIPImageProcessor.from_pretrained(model_name)

        # model: solo la parte "visiva" di CLIP; eval() = modalita' di uso, non di addestramento
        self.model = CLIPVisionModelWithProjection.from_pretrained(model_name).to(self.device).eval()

    @torch.no_grad()   # niente calcolo dei gradienti, non si addestra
    def extract(self, frame_files):
        """Embedding CLIP di una lista di frame: Tensor[T, D]."""

        chunks = []
        
        # i frame vengono elaborati a gruppi di batch_size, per non riempire la memoria
        for i in range(0, len(frame_files), self.batch_size):
            images = [Image.open(p).convert("RGB") for p in frame_files[i:i + self.batch_size]]

            pixels = self.processor(images=images, return_tensors="pt")["pixel_values"].to(self.device)
            embeds = self.model(pixel_values=pixels).image_embeds # [B immagini, D caratteristiche]

            # riportati sulla CPU in float32, per poterli salvare e riusare ovunque
            chunks.append(embeds.float().cpu())

        # i gruppi vengono riuniti in un'unica tabella, una riga per frame
        return torch.cat(chunks, dim=0)                              



def run(video_ids, model_name=DEFAULT_MODEL, batch_size=BATCH_SIZE, force=False):
    """Estrae e salva le feature dei video indicati (salta quelli gia' fatti, tranne con force=True)."""

    todo = [v for v in video_ids if force or not features_path(v, model_name).exists()]
    print(f"Feature {model_short_name(model_name)}: {len(video_ids)} video, da elaborare {len(todo)}")


    if not todo: # se non ci sono video da elaborare ritorna
        return

    
    extractor = FeatureExtractor(model_name, batch_size)
    total_frames, t_start = 0, time.time()

    for idx, vid in enumerate(todo, 1):
        frames = list_frames(vid)
        t0 = time.time()
        feats = extractor.extract(frames)
        elapsed = time.time() - t0

        # salvataggio atomico
        out = features_path(vid, model_name)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".pt.tmp")
        torch.save({"features": feats, "fps": FPS, "model": model_name,
                    "frames": [p.name for p in frames]}, tmp)
        tmp.replace(out)

        total_frames += len(frames)
        print(f"  [{idx}/{len(todo)}] {vid}: {len(frames)} frame -> {tuple(feats.shape)} "
              f"in {elapsed:.1f}s ({len(frames) / max(elapsed, 1e-6):.0f} frame/s)")

    total = time.time() - t_start
    print(f"Completato: {total_frames} frame in {total:.1f}s. Feature in {FEATURES_DIR / model_short_name(model_name)}")