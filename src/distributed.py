"""Tema 6 (parte distribuida): entrenamiento con DistributedDataParallel (DDP) de PyTorch.

Idea de DDP (paralelismo de datos):
  - Se lanzan `world` procesos; cada uno tiene una COPIA COMPLETA del modelo.
  - Un DistributedSampler le da a cada proceso una parte distinta de cada lote.
  - En backward, DDP promedia los gradientes entre procesos (all-reduce) en CADA paso.
  - Todas las copias aplican el mismo gradiente promedio: los pesos son idénticos siempre.
  Resultado: equivale a entrenar con un lote global de `world × batch` en una sola máquina.

En esta PC hay una sola GPU y Windows no tiene NCCL, así que los procesos corren en CPU
con el backend `gloo` (el que funciona en Windows). Es una demostración de cómo funciona,
no una forma de entrenar más rápido: en una PC real se usaría 1 proceso por GPU.

Uso por terminal (también lo llama notebooks/tema6_distribuido.ipynb):
    python -m src.distributed equivalencia
    python -m src.distributed entrenar --world 2
"""
import argparse
import json
import os
import time
from pathlib import Path

import pandas as pd
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from .datasets import MangoLeafDataset
from .models import build_model, get_norm
from .transforms import get_eval_tf, get_train_tf
from .utils import MODELS_DIR, RESULTS_DIR, SEED, SPLITS_DIR, get_data_root, set_seed

MODEL = "efficientnet_b0"
PORT = 29531
N_CORES = 6                     # núcleos físicos del Ryzen 5 5600H: se reparten entre los procesos


def subset_train(n_per_class, seed=SEED):
    """Submuestra estratificada del train (solo train: el val y el test no se tocan)."""
    df = pd.read_csv(SPLITS_DIR / "train.csv")
    sub = df.groupby("label", group_keys=False).sample(n=n_per_class, random_state=seed)
    return sub.sample(frac=1, random_state=seed).reset_index(drop=True)      # mezcla las clases


def _init(rank, world, port):
    """Cada proceso se une al grupo. El de rank 0 abre un servidor TCP local al que se conectan los demás."""
    os.environ.setdefault("USE_LIBUV", "0")          # en Windows, el TCPStore de PyTorch se compila sin libuv
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world)
    torch.set_num_threads(max(1, N_CORES // world))


def _param_checksum(model):
    """Suma de todos los pesos: si los procesos están sincronizados, coincide exactamente."""
    with torch.no_grad():
        return float(sum(p.double().sum() for p in model.parameters()))


# ---------------------------------------------------------------------------
# Experimento 1: ¿DDP con 2 procesos × lote 8 da lo mismo que 1 proceso × lote 16?
# ---------------------------------------------------------------------------
def _worker_equivalencia(rank, world, port, df, data_root, steps, global_batch, out_path):
    _init(rank, world, port)
    set_seed()
    mean, std = get_norm(MODEL)
    ds = MangoLeafDataset(df, data_root, get_eval_tf(mean=mean, std=std))   # sin augmentation: determinista
    # shuffle=False: el proceso r recibe las imágenes r, r+world, r+2·world, ... -> en cada paso,
    # entre todos los procesos cubren exactamente las mismas imágenes que el lote de 16 de un solo proceso.
    sampler = DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=False)
    loader = DataLoader(ds, batch_size=global_batch // world, sampler=sampler, num_workers=0)

    model = build_model(MODEL, num_classes=8, pretrained=True)
    # eval(): BatchNorm usa sus estadísticas guardadas y no hay dropout. Así la salida no depende del
    # tamaño del lote y la comparación es exacta (en train(), cada proceso normalizaría con su lote de 8).
    model.eval()
    ddp = DDP(model)
    opt = torch.optim.SGD(ddp.parameters(), lr=1e-3, momentum=0.9)   # SGD: lineal en el gradiente
    crit = nn.CrossEntropyLoss()
    for step, (x, y) in enumerate(loader):
        if step == steps:
            break
        opt.zero_grad()
        crit(ddp(x), y).backward()       # aquí DDP hace el all-reduce de los gradientes
        opt.step()
    checksums = [None] * world
    dist.all_gather_object(checksums, _param_checksum(model))
    if rank == 0:
        torch.save(model.state_dict(), out_path)
        json.dump({"world": world, "checksums": checksums}, open(Path(out_path).with_suffix(".json"), "w"))
    dist.destroy_process_group()


def equivalencia(steps=5, global_batch=16, port=PORT):
    """Corre el mismo entrenamiento con 1 y con 2 procesos y compara los pesos finales."""
    df = subset_train(n_per_class=10)                # 80 imágenes = 5 pasos de 16
    data_root = get_data_root()
    res = {}
    for world in (1, 2):
        out = RESULTS_DIR / f"_ddp_equiv_w{world}.pt"
        mp.spawn(_worker_equivalencia, args=(world, port + world, df, data_root, steps, global_batch, out),
                 nprocs=world, join=True)
        res[world] = (torch.load(out), json.load(open(out.with_suffix(".json")))["checksums"])
        out.unlink(); out.with_suffix(".json").unlink()
    w1, w2 = res[1][0], res[2][0]
    set_seed()
    w0 = build_model(MODEL, num_classes=8, pretrained=True).state_dict()    # pesos iniciales (los mismos)
    keys = [k for k in w1 if w1[k].is_floating_point()]
    diffs = [(w1[k].float() - w2[k].float()).abs().max().item() for k in keys]
    cambio = [(w1[k].float() - w0[k].float()).abs().max().item() for k in keys]
    resumen = {
        "pasos": steps, "lote_global": global_batch,
        "max_cambio_pesos_por_entrenar": max(cambio),    # cuánto se movieron los pesos (escala de referencia)
        "max_dif_pesos_1vs2_procesos": max(diffs),       # diferencia entre 1 y 2 procesos (redondeo float32)
        "checksums_rank_w2": res[2][1],
        "ranks_identicos_w2": len(set(res[2][1])) == 1,
    }
    json.dump(resumen, open(RESULTS_DIR / "tema6_ddp_equivalencia.json", "w"), indent=2)
    return resumen


# ---------------------------------------------------------------------------
# Experimento 2: entrenamiento real (con augmentation) con 1 y 2 procesos
# ---------------------------------------------------------------------------
def _worker_entrenar(rank, world, port, df, data_root, epochs, global_batch, lr, out_path):
    _init(rank, world, port)
    set_seed()
    mean, std = get_norm(MODEL)
    ds = MangoLeafDataset(df, data_root, get_train_tf(mean=mean, std=std))
    sampler = DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=True, seed=SEED)
    loader = DataLoader(ds, batch_size=global_batch // world, sampler=sampler, num_workers=0)

    model = build_model(MODEL, num_classes=8, pretrained=True)   # DDP copia los pesos del rank 0 a todos
    ddp = DDP(model)
    torch.manual_seed(SEED + rank)       # augmentation distinta en cada proceso (cada uno ve otras fotos)
    opt = torch.optim.AdamW(ddp.parameters(), lr=lr, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    n_bytes = sum(p.numel() for p in model.parameters()) * 4          # float32
    log, t0, pasos = [], time.time(), 0
    for ep in range(epochs):
        sampler.set_epoch(ep)            # otro barajado en cada época, igual en todos los procesos
        ddp.train()
        tot = torch.zeros(3)             # suma de loss, aciertos, n (de este proceso)
        for x, y in loader:
            opt.zero_grad()
            out = ddp(x)
            loss = crit(out, y)
            loss.backward()
            opt.step()
            pasos += 1
            tot += torch.tensor([loss.item() * len(y), (out.argmax(1) == y).sum().item(), len(y)])
        dist.all_reduce(tot)             # junta las métricas de todos los procesos
        log.append({"epoca": ep + 1, "train_loss": (tot[0] / tot[2]).item(),
                    "train_acc": (tot[1] / tot[2]).item(), "seg": time.time() - t0})
    checksums = [None] * world
    dist.all_gather_object(checksums, _param_checksum(model))
    if rank == 0:
        torch.save(model.state_dict(), out_path)
        json.dump({"world": world, "lote_por_proceso": global_batch // world, "lote_global": global_batch,
                   "imagenes": len(ds), "pasos": pasos, "segundos": time.time() - t0, "log": log,
                   "ranks_identicos": len(set(checksums)) == 1,
                   # all-reduce de anillo: cada proceso envía y recibe ~2·(w-1)/w del tamaño del gradiente por paso
                   "MB_por_proceso_por_paso": 2 * (world - 1) / world * n_bytes / 1e6,
                   "MB_gradiente": n_bytes / 1e6},
                  open(Path(out_path).with_suffix(".json"), "w"), indent=2)
    dist.destroy_process_group()


def entrenar(world, n_per_class=80, epochs=2, global_batch=16, lr=1e-3, port=PORT):
    """Entrena EfficientNetB0 con `world` procesos sobre una submuestra del train.

    Guarda el modelo en models/efficientnet_b0_ddp_w{world}.pt y el registro en
    results/tema6_ddp_w{world}.json (la evaluación con el val la hace el notebook, en GPU).
    """
    df = subset_train(n_per_class)
    out = MODELS_DIR / f"{MODEL}_ddp_w{world}.pt"
    mp.spawn(_worker_entrenar, args=(world, port + 10 + world, df, get_data_root(), epochs, global_batch, lr, out),
             nprocs=world, join=True)
    res_path = RESULTS_DIR / f"tema6_ddp_w{world}.json"
    out.with_suffix(".json").replace(res_path)
    return json.load(open(res_path))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("experimento", choices=["equivalencia", "entrenar"])
    ap.add_argument("--world", type=int, default=2)
    a = ap.parse_args()
    print(json.dumps(equivalencia() if a.experimento == "equivalencia" else entrenar(a.world), indent=2))
