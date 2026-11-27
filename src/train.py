"""Bucle de entrenamiento y evaluación (con precisión mixta AMP para ahorrar VRAM)."""
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .utils import get_device


def train_one_epoch(model, loader, optimizer, criterion, device, scaler, accum_steps=1):
    """Una época de entrenamiento. accum_steps>1 simula un batch más grande
    (útil para ViT/Swin con poca VRAM)."""
    model.train()
    total_loss, correct, n = 0.0, 0, 0
    optimizer.zero_grad(set_to_none=True)
    for step, (x, y) in enumerate(loader):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            out = model(x)
            loss = criterion(out, y) / accum_steps
        scaler.scale(loss).backward()
        if (step + 1) % accum_steps == 0 or step + 1 == len(loader):
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        total_loss += loss.item() * accum_steps * len(y)
        correct += (out.argmax(1) == y).sum().item()
        n += len(y)
    return total_loss / n, correct / n


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """Devuelve loss, accuracy, probabilidades y etiquetas (para métricas y ensambles)."""
    model.eval()
    total_loss, probs, labels = 0.0, [], []
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            out = model(x)
        total_loss += criterion(out.float(), y).item() * len(y)
        probs.append(out.float().softmax(1).cpu())
        labels.append(y.cpu())
    probs, labels = torch.cat(probs).numpy(), torch.cat(labels).numpy()
    acc = float((probs.argmax(1) == labels).mean())
    return total_loss / len(labels), acc, probs, labels


def fit(model, train_loader, val_loader, epochs=10, lr=1e-4, weight_decay=1e-4,
        patience=3, ckpt_path=None, accum_steps=1, device=None, verbose=True,
        on_epoch_end=None):
    """Entrena con AdamW + cosine LR y early stopping sobre la LOSS de VALIDACIÓN.

    Se usa la loss (y no la accuracy) porque la accuracy en val llega a 100 % y ya
    no distingue entre épocas ni entre modelos; la loss sigue bajando mientras el
    modelo gana confianza en las respuestas correctas.

    on_epoch_end(epoch, val_loss, val_acc): función opcional que se llama al final
    de cada época (la usa Optuna/Hyperband para reportar y podar trials).

    Guarda el mejor checkpoint en `ckpt_path`. Nunca toca el conjunto de test.
    Devuelve (history, mejor_val_loss).
    """
    device = device or get_device()
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_loss, bad_epochs = float("inf"), 0
    for ep in range(1, epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, criterion, device, scaler, accum_steps)
        va_loss, va_acc, _, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step()
        for k, v in zip(history, (tr_loss, tr_acc, va_loss, va_acc)):
            history[k].append(v)
        if verbose:
            print(f"Época {ep:02d} | train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
                  f"val loss {va_loss:.4f} acc {va_acc:.4f} | {time.time() - t0:.0f}s")
        if on_epoch_end is not None:
            on_epoch_end(ep, va_loss, va_acc)   # puede lanzar optuna.TrialPruned para cortar el trial
        if va_loss < best_loss:
            best_loss, bad_epochs = va_loss, 0
            if ckpt_path:
                Path(ckpt_path).parent.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), ckpt_path)
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                if verbose:
                    print(f"Early stopping en la época {ep}")
                break
    return history, best_loss
