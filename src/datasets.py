"""Data generator: Dataset que lee imágenes desde disco a partir de los CSV de splits/."""
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from .transforms import get_eval_tf, get_train_tf
from .utils import SEED, SPLITS_DIR, get_data_root, seed_worker


class MangoLeafDataset(Dataset):
    """Lee UNA imagen a la vez (nunca carga todo el dataset en memoria).

    Las rutas del CSV son relativas a `data_root`, así el mismo CSV sirve en
    esta PC, en la del laboratorio o en Colab.
    """

    def __init__(self, csv_or_df, data_root=None, transform=None):
        if isinstance(csv_or_df, (str, Path)):
            self.df = pd.read_csv(csv_or_df)
        else:
            self.df = csv_or_df.reset_index(drop=True)
        self.root = Path(data_root) if data_root else get_data_root()
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(self.root / row["path"]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, int(row["label_idx"])


def _loader(ds, shuffle, batch_size, num_workers, seed=SEED):
    g = torch.Generator().manual_seed(seed)  # mismo orden de barajado en cada corrida
    return DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle, generator=g,
        num_workers=num_workers, pin_memory=torch.cuda.is_available(),
        worker_init_fn=seed_worker, persistent_workers=num_workers > 0,
    )


def make_loaders(batch_size=32, num_workers=2, data_root=None, include_test=False,
                 train_tf=None, eval_tf=None, synthetic=None, real_train=True, seed=SEED):
    """DataLoaders de train/val (y test solo si se pide explícitamente, al final).

    train_tf / eval_tf permiten usar otras transformaciones (por defecto, las de src/transforms.py).
    synthetic: CSV o DataFrame de imágenes generadas por la GAN (rutas relativas a splits/).
               Se agregan SOLO al train. Con real_train=False el train es solo sintético.
    seed: semilla del barajado del train (para repetir un experimento con otra semilla).
    """
    root = data_root or get_data_root()
    train_tf, eval_tf = train_tf or get_train_tf(), eval_tf or get_eval_tf()
    parts = [MangoLeafDataset(SPLITS_DIR / "train.csv", root, train_tf)] if real_train else []
    if synthetic is not None:
        parts.append(MangoLeafDataset(synthetic, SPLITS_DIR, train_tf))
    train_ds = parts[0] if len(parts) == 1 else ConcatDataset(parts)
    loaders = [
        _loader(train_ds, True, batch_size, num_workers, seed),
        _loader(MangoLeafDataset(SPLITS_DIR / "val.csv", root, eval_tf), False, batch_size, num_workers),
    ]
    if include_test:
        loaders.append(_loader(MangoLeafDataset(SPLITS_DIR / "test.csv", root, eval_tf), False, batch_size, num_workers))
    return tuple(loaders)


def make_fold_loaders(fold, batch_size=32, num_workers=2, data_root=None,
                      train_tf=None, eval_tf=None):
    """K-fold (Tema 3): el fold `fold` es validación y el resto entrenamiento."""
    root = data_root or get_data_root()
    train_tf, eval_tf = train_tf or get_train_tf(), eval_tf or get_eval_tf()
    df = pd.read_csv(SPLITS_DIR / "trainval_folds.csv")
    tr, va = df[df.fold != fold], df[df.fold == fold]
    return (
        _loader(MangoLeafDataset(tr, root, train_tf), True, batch_size, num_workers),
        _loader(MangoLeafDataset(va, root, eval_tf), False, batch_size, num_workers),
    )
