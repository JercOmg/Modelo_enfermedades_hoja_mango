"""Aprendizaje federado (Tema 6): FedAvg implementado a mano en PyTorch.

Idea de FedAvg (McMahan et al., 2017):
  1. El servidor envía el modelo global a cada cliente.
  2. Cada cliente entrena unas épocas SOLO con sus datos (que nunca salen del cliente).
  3. El servidor promedia los pesos recibidos, ponderando por nº de imágenes de cada cliente.
  4. Se repite durante varias rondas.
"""
import copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .datasets import MangoLeafDataset, _loader
from .train import train_one_epoch
from .utils import SEED, get_data_root


def split_clients(df: pd.DataFrame, n_clients: int, iid: bool = True, alpha: float = 0.5,
                  seed: int = SEED) -> pd.Series:
    """Asigna cada imagen a un cliente (0..n_clients-1), moviendo GRUPOS completos
    (la misma hoja nunca queda en dos clientes).

    iid=True : cada cliente recibe ~la misma proporción de cada clase.
    iid=False: no-IID; para cada clase, la proporción por cliente sale de una
               Dirichlet(alpha). Con alpha chico (0.1–0.5) algunos clientes casi
               no tienen ciertas clases, como pasaría con huertos reales.
    """
    rng = np.random.default_rng(seed)
    out = pd.Series(-1, index=df.index, dtype=int)
    for _, sub in df.groupby("label"):
        props = np.full(n_clients, 1 / n_clients) if iid else rng.dirichlet([alpha] * n_clients)
        sizes = sub.groupby("group").size()
        ids = sizes.index.to_numpy().copy(); rng.shuffle(ids)
        ids = sorted(ids, key=lambda g: -sizes[g])          # grupos de mayor a menor
        count = np.zeros(n_clients)
        for g in ids:
            k = int(np.argmax(props * len(sub) - count))     # cliente con mayor déficit
            out[sub.index[sub.group == g]] = k
            count[k] += sizes[g]
    return out


def make_client_loaders(df: pd.DataFrame, assignment: pd.Series, transform, batch_size: int = 32,
                        num_workers: int = 2, data_root=None):
    """Un DataLoader por cliente con SUS imágenes (simula que cada huerto tiene sus fotos).
    Los clientes sin imágenes se omiten."""
    root = data_root or get_data_root()
    loaders = []
    for cid in sorted(assignment.unique()):
        sub = df[assignment == cid]
        if len(sub):
            loaders.append(_loader(MangoLeafDataset(sub, root, transform), True, batch_size, num_workers))
    return loaders


def local_train(global_model: nn.Module, loader, epochs: int = 1, lr: float = 1e-4,
                weight_decay: float = 1e-4, device=None):
    """Entrenamiento local de UN cliente a partir de una copia del modelo global.
    Devuelve los pesos entrenados (en CPU) y el nº de imágenes del cliente."""
    model = copy.deepcopy(global_model).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=lr, weight_decay=weight_decay)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    for _ in range(epochs):
        loss, acc = train_one_epoch(model, loader, optimizer, criterion, device, scaler)
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    del model
    return state, len(loader.dataset), loss, acc


def fedavg(states, weights):
    """Promedio ponderado de los state_dict de los clientes.

    Los tensores de punto flotante (pesos y estadísticas de BatchNorm) se promedian.
    Los enteros (p. ej. `num_batches_tracked` de BatchNorm) no tienen sentido
    promediados: se toma el del primer cliente.
    """
    w = torch.tensor(weights, dtype=torch.float64)
    w = w / w.sum()
    avg = {}
    for k, v0 in states[0].items():
        if v0.is_floating_point():
            avg[k] = sum(wi * s[k].double() for wi, s in zip(w, states)).to(v0.dtype)
        else:
            avg[k] = v0.clone()
    return avg


def federated_round(global_model: nn.Module, client_loaders, local_epochs: int = 1,
                    lr: float = 1e-4, device=None):
    """Una ronda de FedAvg: todos los clientes entrenan localmente y el servidor
    promedia. Actualiza `global_model` en el lugar y devuelve métricas por cliente."""
    states, sizes, metrics = [], [], []
    for cid, loader in enumerate(client_loaders):
        state, n, loss, acc = local_train(global_model, loader, local_epochs, lr, device=device)
        states.append(state); sizes.append(n)
        metrics.append({"client": cid, "n": n, "train_loss": loss, "train_acc": acc})
    global_model.load_state_dict(fedavg(states, sizes))
    if device is not None and device.type == "cuda":
        torch.cuda.empty_cache()
    return metrics
