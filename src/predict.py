"""Predicción con los modelos ya entrenados sobre fotos sueltas (sin DataLoader).

Sirve para probar fotos nuevas (por ejemplo, de internet) y para una demo en vivo:
    python -m src.predict foto1.jpg foto2.jpg
    python -m src.predict "demo/*.jpg"
No entrena ni ajusta nada: solo carga checkpoints y predice.
"""
import argparse
import glob
import json

import joblib
import numpy as np
import torch
from PIL import Image, ImageOps

from .ensembles import predict_stacking, soft_voting
from .models import build_model, get_norm
from .transforms import get_border_tf, get_eval_tf
from .utils import MODELS_DIR, RESULTS_DIR, ROOT, SPLITS_DIR, get_device

CLASSES = list(json.load(open(SPLITS_DIR / "class_to_idx.json")))
# Las 6 configuraciones del Tema 3 (nombre del checkpoint -> modelo)
RUNS = {"densenet121_baseline": "densenet121", "densenet121_hyperband": "densenet121",
        "efficientnet_b0_baseline": "efficientnet_b0", "resnet50_baseline": "resnet50",
        "vit_b16_baseline": "vit_b16", "swin_t_baseline": "swin_t"}


def abrir(ruta):
    """Abre una foto en RGB respetando la rotación EXIF (las fotos de celular suelen traerla)."""
    return ImageOps.exif_transpose(Image.open(ruta)).convert("RGB")


@torch.no_grad()
def predict_probs(ckpts, model_name, imgs, device=None, borde=False, batch_size=16):
    """Probabilidades (n_fotos × 8), promediando los checkpoints `ckpts` (nombres sin .pt).

    Mismo preprocesamiento que en val/test: recorte cuadrado central a 224 y la
    normalización del preentrenamiento del modelo. borde=True tapa el centro (modelo "solo borde").
    """
    device = device or get_device()
    mean, std = get_norm(model_name)
    tf = get_border_tf(train=False, mean=mean, std=std) if borde else get_eval_tf(mean=mean, std=std)
    x_all = torch.stack([tf(im) for im in imgs])
    total = np.zeros((len(imgs), len(CLASSES)))
    model = build_model(model_name, num_classes=len(CLASSES), pretrained=False).to(device).eval()
    for ck in ckpts:
        model.load_state_dict(torch.load(MODELS_DIR / f"{ck}.pt", map_location=device))
        for i in range(0, len(imgs), batch_size):
            x = x_all[i:i + batch_size].to(device)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                out = model(x)
            total[i:i + batch_size] += out.float().softmax(1).cpu().numpy()
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return total / len(ckpts)


def predict_folds(run, imgs, device=None):
    """Promedio de los 5 checkpoints del K-fold de una configuración (como en el test final)."""
    return predict_probs([f"{run}_cv_fold{k}" for k in range(5)], RUNS[run], imgs, device)


def predict_hibrido(imgs, device=None, base=None):
    """Ensamble Híbrido del Tema 5. Devuelve {"Soft voting": probs, "Stacking": probs}.

    base: dict {run: probs de sus 5 folds} ya calculadas, para no repetir la inferencia.
    """
    cfg = json.load(open(RESULTS_DIR / "tema5_ensambles_config.json", encoding="utf-8"))["Híbrido"]
    base = dict(base) if base is not None else {r: predict_folds(r, imgs, device) for r in RUNS}
    base["densenet_homogeneo"] = soft_voting([base["densenet121_baseline"], base["densenet121_hyperband"]])
    ps = [base[m] for m in cfg["miembros"]]                  # mismo orden que al ajustar el stacking
    meta = joblib.load(ROOT / cfg["stacking_modelo"])
    return {"Soft voting": soft_voting(ps), "Stacking": predict_stacking(meta, ps)}


def main():
    ap = argparse.ArgumentParser(description="Clasifica fotos de hojas de mango con Swin-T (promedio de sus 5 folds).")
    ap.add_argument("fotos", nargs="+", help="rutas de las fotos (acepta comodines, p. ej. demo/*.jpg)")
    ap.add_argument("--top", type=int, default=3, help="cuántas clases mostrar por foto")
    args = ap.parse_args()
    # PowerShell no expande los comodines (*.jpg), así que se resuelven aquí
    fotos = [r for f in args.fotos for r in (sorted(glob.glob(f)) or [f])]
    probs = predict_folds("swin_t_baseline", [abrir(f) for f in fotos])
    for f, p in zip(fotos, probs):
        print(f"\n{f}")
        for k in np.argsort(-p)[:args.top]:
            print(f"  {CLASSES[k]:18s} {100 * p[k]:5.1f} %")


if __name__ == "__main__":
    main()
