"""Control `real_dup` del experimento de aumento con la GAN (Tema 1).

    python -m src.gan_control

Cada foto real aparece 2 veces por época (con aumentos distintos). Así hace los mismos pasos
de gradiente por época que `mas100` (reales + 100 % sintéticas) y con el mismo plan de learning
rate, pero SIN imágenes sintéticas. Reemplaza a `real_2x`, que el early stopping cortaba antes.
Se agregó después de ver el test. Entrena con train y elige el checkpoint con val.
"""
import json
import time

import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import ConcatDataset

from .datasets import _loader, make_loaders
from .models import build_model, get_norm
from .train import evaluate, fit
from .transforms import get_eval_tf, get_train_tf
from .utils import MODELS_DIR, RESULTS_DIR, get_device, set_seed

SALIDA = RESULTS_DIR / "tema1_gan_control_dup.csv"


def main():
    base = json.load(open(RESULTS_DIR / "efficientnet_b0_baseline_metrics.json"))
    epochs, lr, wd, bs, patience = (base[k] for k in ["epochs", "lr", "weight_decay", "batch_size", "patience"])
    mean, std = get_norm("efficientnet_b0")
    device = get_device()
    filas = pd.read_csv(SALIDA).to_dict("records") if SALIDA.exists() else []
    for seed in (42, 43, 44):
        if any(f["seed"] == seed for f in filas):
            continue                                    # ya hecha (permite reanudar)
        set_seed(seed)
        tr, va = make_loaders(batch_size=bs, num_workers=2, train_tf=get_train_tf(mean=mean, std=std),
                              eval_tf=get_eval_tf(mean=mean, std=std), seed=seed)
        tr = _loader(ConcatDataset([tr.dataset, tr.dataset]), True, bs, 2, seed)
        modelo = build_model("efficientnet_b0", num_classes=8).to(device)
        ckpt = MODELS_DIR / f"efficientnet_b0_gan_real_dup_s{seed}.pt"
        t0 = time.time()
        hist, _ = fit(modelo, tr, va, epochs=epochs, lr=lr, weight_decay=wd, patience=patience,
                      ckpt_path=ckpt, device=device, verbose=False)
        modelo.load_state_dict(torch.load(ckpt, map_location=device))
        loss, acc, probs, labels = evaluate(modelo, va, nn.CrossEntropyLoss(), device)
        n_ep = len(hist["val_loss"])
        filas.append({"experimento": "real_dup", "seed": seed, "n_train": len(tr.dataset), "val_loss": loss, "val_acc": acc,
                      "val_f1": f1_score(labels, probs.argmax(1), average="macro"),
                      "errores": int((probs.argmax(1) != labels).sum()), "epocas": n_ep,
                      "pasos": n_ep * len(tr), "minutos": (time.time() - t0) / 60})
        print(filas[-1], flush=True)
        pd.DataFrame(filas).to_csv(SALIDA, index=False)
        del modelo, tr, va
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
