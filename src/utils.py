"""Utilidades comunes: semilla, dispositivo y rutas del proyecto."""
import os
import random
from pathlib import Path

import numpy as np
import torch

SEED = 42

# Rutas del proyecto (independientes de desde dónde se ejecute el notebook)
ROOT = Path(__file__).resolve().parents[1]
SPLITS_DIR = ROOT / "splits"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

# Versión fija del dataset: si el autor lo actualiza en Kaggle, seguimos usando la misma
KAGGLE_DATASET = "warcoder/mango-leaf-disease-dataset/versions/1"


def set_seed(seed: int = SEED, deterministic: bool = True) -> None:
    """Fija todas las semillas para que los experimentos sean reproducibles."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    # deterministic=True es más reproducible pero algo más lento
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def seed_worker(worker_id: int) -> None:
    """Semilla distinta pero reproducible para cada worker del DataLoader."""
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_data_root() -> Path:
    """Carpeta donde están las imágenes.

    Prioridad: variable de entorno MANGO_DATA_ROOT -> caché de kagglehub
    (si ya se descargó, no vuelve a descargar).
    """
    env = os.environ.get("MANGO_DATA_ROOT")
    if env:
        return Path(env)
    import kagglehub
    return Path(kagglehub.dataset_download(KAGGLE_DATASET))
