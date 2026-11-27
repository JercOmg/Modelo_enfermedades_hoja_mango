"""Versión 2: Swin-T con 9 clases (las 8 + "Otro") y fondos cambiados.

    python -m src.v2 preparar     # separa hojas, arma los fondos y reparte las fuentes (una vez)
    python -m src.v2 entrenar     # 5 folds (reanudable: salta los que ya tienen resultado)

Idea: en el dataset el fondo delata la clase, así que el modelo debe ver la MISMA hoja sobre
fondos distintos (incluidos los de otras clases). Y para decir "esto no es una hoja de mango"
necesita ejemplos de lo que no lo es. Las hojas de otras plantas pasan por el mismo montaje que
las de mango: si no, "foto montada" o "fondo claro" delatarían la respuesta.

Las imágenes externas van fuera de OneDrive, en ~/datasets_externos (o DATASETS_EXTERNOS).
Los criterios de decisión están en results/v2_preregistro.md, escritos antes de entrenar.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import ConcatDataset, Dataset

from .datasets import MangoLeafDataset, _loader
from .models import build_model, get_norm
from .segment import alfa_suave, mascara_hoja
from .train import evaluate, fit
from .transforms import CenterSquare, get_eval_tf, get_train_tf
from .utils import MODELS_DIR, RESULTS_DIR, SEED, SPLITS_DIR, get_data_root, get_device, set_seed

CLASES = list(json.load(open(SPLITS_DIR / "class_to_idx.json"))) + ["Otro"]
OTRO = 8
MODELO, LADO = "swin_t", 256
EXT = Path(os.environ.get("DATASETS_EXTERNOS", Path.home() / "datasets_externos"))
CACHE = EXT / "v2_cache"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Cuántas categorías de cada fuente van a train / val / test (las de test no se ven nunca al entrenar)
REPARTO = {"flavia": (20, 4, 8), "plantdoc": (8, 2, 3), "imagenette": (6, 1, 3), "dtd": (31, 5, 11)}
N_TEST = 200                # imágenes de test por fuente
N_OTRO_EPOCA = 1000         # ejemplos de "Otro" por época (una clase de mango tiene ~340)
P_MONTAJE = 0.5             # fracción de fotos de mango que se ven con otro fondo


# ------------------------------------------------------------------ 1. Preparación
def _abrir(p):
    return CenterSquare(LADO)(Image.open(p).convert("RGB"))


def especie_flavia(n):
    """Flavia numera las fotos 1001–3621 y reparte las especies por rangos contiguos."""
    rangos = [(1001, 1059), (1060, 1122), (1123, 1194), (1195, 1267), (1268, 1323), (1324, 1385), (1386, 1437), (1438, 1496),
              (1497, 1551), (1552, 1616), (2001, 2050), (2051, 2113), (2114, 2165), (2166, 2230), (2231, 2290), (2291, 2346),
              (2347, 2423), (2424, 2485), (2486, 2546), (2547, 2612), (2616, 2675), (3001, 3055), (3056, 3110), (3111, 3175),
              (3176, 3229), (3230, 3281), (3282, 3334), (3335, 3389), (3390, 3446), (3447, 3510), (3511, 3563), (3566, 3621)]
    for i, (a, b) in enumerate(rangos):
        if a <= n <= b:
            return f"especie{i + 1:02d}"
    return None


def listar_fuentes():
    """DataFrame con todas las imágenes externas: fuente, categoría y ruta."""
    filas = []
    for p in (EXT / "flavia").rglob("*.jpg"):
        esp = especie_flavia(int(p.stem)) if p.stem.isdigit() else None
        if esp:
            filas.append(("flavia", esp, p))
    for p in (EXT / "imagenette").rglob("*.JPEG"):
        filas.append(("imagenette", p.parent.name, p))
    for p in (EXT / "dtd").rglob("*.jpg"):
        filas.append(("dtd", p.parent.name, p))
    raiz = Path.home() / ".cache/kagglehub/datasets/nirmalsankalana/plantdoc-dataset"
    for p in raiz.rglob("*"):
        if p.suffix.lower() in IMG_EXT:
            filas.append(("plantdoc", p.parent.name.replace("_", " ").split()[0].lower(), p))     # planta, no enfermedad
    return pd.DataFrame(filas, columns=["fuente", "categoria", "ruta"])


def preparar():
    CACHE.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    # a) Reparto por categoría de cada fuente
    df = listar_fuentes()
    df["ruta"] = df.ruta.astype(str)
    df["parte"] = ""
    for f, (a, b, c) in REPARTO.items():
        cats = sorted(df[df.fuente == f].categoria.unique())
        assert len(cats) == a + b + c, (f, len(cats), cats)
        rng.shuffle(cats)
        parte = {**dict.fromkeys(cats[:a], "train"), **dict.fromkeys(cats[a:a + b], "val"), **dict.fromkeys(cats[a + b:], "test")}
        df.loc[df.fuente == f, "parte"] = df[df.fuente == f].categoria.map(parte)
    # Se limita lo que no hace falta (Imagenette tiene 13 mil): 1.500 por fuente en train y 300 en val
    tope = {"train": 1500, "val": 300, "test": N_TEST}
    partes = [g.sample(min(len(g), tope[p]), random_state=SEED) for (f, p), g in df.groupby(["fuente", "parte"])]
    df = pd.concat(partes, ignore_index=True)

    # b) Imágenes externas a 256 px (recorte cuadrado central, igual que el mango)
    ok, arr = [], np.lib.format.open_memmap(CACHE / "ext_rgb.npy", "w+", np.uint8, (len(df), LADO, LADO, 3))
    for i, r in enumerate(df.ruta):
        try:
            arr[i] = np.asarray(_abrir(r)); ok.append(True)
        except Exception as e:                           # imagen dañada: se descarta
            print("  no se pudo leer", r, type(e).__name__); ok.append(False)
    df["ok"] = ok
    arr.flush()

    # c) Recorte de la hoja (alfa): Flavia y mango (train, val y test). El mango de test solo se usa para EVALUAR con otros fondos
    mango = pd.concat([pd.read_csv(SPLITS_DIR / f"{s}.csv").assign(parte=s) for s in ["train", "val", "test"]], ignore_index=True)
    folds = pd.read_csv(SPLITS_DIR / "trainval_folds.csv").set_index("path").fold
    mango["fold"] = mango.path.map(folds).fillna(-1).astype(int)
    root = get_data_root()
    rgb_m = np.lib.format.open_memmap(CACHE / "mango_rgba.npy", "w+", np.uint8, (len(mango), LADO, LADO, 4))
    vac_m = np.lib.format.open_memmap(CACHE / "mango_vacio.npy", "w+", np.uint8, (len(mango), LADO, LADO, 3))
    inf = []
    for i, p in enumerate(mango.path):
        a = np.asarray(_abrir(root / p))
        mk, x = mascara_hoja(a)
        rgb_m[i, ..., :3], rgb_m[i, ..., 3] = a, (255 * alfa_suave(mk)).astype(np.uint8)
        vac_m[i] = fondo_vacio(a, mk)
        inf.append({"ok": x["ok"], "toca": toca_borde(mk)})
    mango[["seg_ok", "toca"]] = pd.DataFrame(inf)[["ok", "toca"]].to_numpy()
    rgb_m.flush(); vac_m.flush()
    mango.to_csv(CACHE / "mango.csv", index=False)

    fl = np.flatnonzero(df.fuente.eq("flavia") & df.ok)
    alfa = np.lib.format.open_memmap(CACHE / "ext_alfa.npy", "w+", np.uint8, (len(df), LADO, LADO))
    seg = np.zeros(len(df), bool)
    for i in fl:
        mk, x = mascara_hoja(np.asarray(arr[i]))
        alfa[i], seg[i] = (255 * alfa_suave(mk)).astype(np.uint8), x["ok"]
    alfa.flush()
    df["seg_ok"] = seg
    df.to_csv(CACHE / "externas.csv", index=False)
    print(df[df.ok].groupby(["fuente", "parte"]).agg(n=("ruta", "size"), categorias=("categoria", "nunique"), recortadas=("seg_ok", "sum")).to_string())
    print(mango.groupby("parte").seg_ok.agg(["size", "sum"]).to_string())


def toca_borde(mk):
    """¿La hoja sale de la foto? (si se achicara, se vería el corte)"""
    return bool((np.concatenate([mk[0], mk[-1], mk[:, 0], mk[:, -1]]).mean()) > 0.01)


def fondo_vacio(a, mk):
    """La misma foto sin la hoja: el hueco se rellena con el fondo estimado + su ruido."""
    from scipy import ndimage as ndi
    h, w = mk.shape
    gr = ndi.binary_dilation(mk, iterations=7)
    libre = ~gr
    if libre.mean() < 0.05:
        return np.full_like(a, np.median(a.reshape(-1, 3), 0).astype(np.uint8))
    yy, xx = np.mgrid[-1:1:h * 1j, -1:1:w * 1j]
    A = np.stack([np.ones_like(xx), xx, yy, xx * yy, xx ** 2, yy ** 2], -1)
    coef, *_ = np.linalg.lstsq(A[libre], a[libre].astype(np.float32), rcond=None)
    sup = A @ coef
    ruido = np.random.default_rng(int(a.sum()) % 2**32).normal(0, (a[libre] - sup[libre]).std(0) * 0.6, a.shape)
    b = np.clip(ndi.gaussian_filter(gr.astype(np.float32), 3), 0, 1)[..., None]
    return np.clip(a * (1 - b) + (sup + ruido) * b, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ 2. Montaje de hojas sobre fondos
def componer(rgba, fondo, toca, rng):
    """Pega la hoja `rgba` sobre `fondo` (256×256). Si la hoja salía de la foto, solo se agranda."""
    im = Image.fromarray(rgba)
    if rng.random() < 0.5:
        im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if rng.random() < 0.5:
        im = im.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    if toca:                                             # giro de 90° y agrandar: el corte queda afuera
        im = im.rotate(90 * int(rng.integers(4)))
        esc, dx, dy = rng.uniform(1.0, 1.3), 0, 0
    else:
        im = im.rotate(float(rng.uniform(-180, 180)), Image.Resampling.BICUBIC)
        esc = rng.uniform(0.6, 1.5)
        dx, dy = rng.uniform(-0.12, 0.12, 2) * LADO
    n = max(8, int(LADO * esc))
    im = im.resize((n, n), Image.Resampling.BILINEAR)
    lienzo = Image.new("RGBA", (LADO, LADO), (0, 0, 0, 0))
    lienzo.paste(im, (int((LADO - n) / 2 + dx), int((LADO - n) / 2 + dy)))
    a = np.asarray(lienzo).astype(np.float32)
    hoja, al = a[..., :3], a[..., 3:] / 255
    hoja = hoja * rng.uniform(0.75, 1.2) * rng.uniform(0.95, 1.05, 3)         # luz y tono distintos a los del fondo
    f = fondo.astype(np.float32) * rng.uniform(0.75, 1.15)
    if rng.random() < 0.5:                               # sombra suave debajo de la hoja
        s = np.asarray(Image.fromarray((al[..., 0] * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(float(rng.uniform(3, 9))))) / 255
        s = np.roll(s, tuple(int(v) for v in rng.integers(-8, 9, 2)), (0, 1))[..., None]
        f = f * (1 - rng.uniform(0.15, 0.5) * s)
    out = Image.fromarray(np.clip(hoja * al + f * (1 - al), 0, 255).astype(np.uint8))
    if rng.random() < 0.4:                               # desenfoque global leve: une hoja y fondo
        out = out.filter(ImageFilter.GaussianBlur(float(rng.uniform(0.3, 1.0))))
    return out


class Fondos:
    """Banco de imágenes de fondo y de hojas recortadas (memmap: no carga todo en memoria)."""

    def __init__(self, parte, mango_idx):
        self.parte = parte
        self.mango_idx = np.asarray(mango_idx)            # fotos de mango cuyo fondo vacío se puede usar
        e = pd.read_csv(CACHE / "externas.csv")
        e = e[e.ok & (e.parte == parte)]
        self.ids = {f: g.index.to_numpy() for f, g in e.groupby("fuente")}
        self.flavia_seg = e.index[(e.fuente == "flavia") & e.seg_ok].to_numpy()
        self._m = None

    def __getstate__(self):                              # los workers de Windows reabren los archivos
        return {**self.__dict__, "_m": None}

    @property
    def m(self):
        if self._m is None:
            self._m = {n: np.load(CACHE / f"{n}.npy", mmap_mode="r") for n in ["ext_rgb", "ext_alfa", "mango_rgba", "mango_vacio"]}
        return self._m

    def externa(self, fuente, rng):
        """Recorte al azar de una imagen externa, como fondo."""
        a = Image.fromarray(np.asarray(self.m["ext_rgb"][rng.choice(self.ids[fuente])]))
        s = int(LADO * rng.uniform(0.5, 1.0)); x, y = rng.integers(0, LADO - s + 1, 2)
        return np.asarray(a.crop((x, y, x + s, y + s)).resize((LADO, LADO), Image.Resampling.BILINEAR))

    def liso(self, rng):
        """Color liso con degradado suave y un poco de ruido."""
        c0, c1 = rng.uniform(0, 255, 3), None
        c1 = np.clip(c0 + rng.normal(0, 35, 3), 0, 255)
        t = np.linspace(0, 1, LADO)[:, None, None]
        a = c0 * (1 - t) + c1 * t + rng.normal(0, rng.uniform(0, 8), (LADO, LADO, 3))
        a = np.clip(a, 0, 255).astype(np.uint8)
        return np.rot90(a, int(rng.integers(4))).copy()

    def vacio(self, rng):
        """Fondo real del dataset de mango, sin la hoja (de una foto al azar: casi siempre de OTRA clase)."""
        return np.asarray(self.m["mango_vacio"][rng.choice(self.mango_idx)])

    def uno(self, rng):
        u = rng.random()
        if u < 0.35: return self.vacio(rng)
        if u < 0.55: return self.externa("dtd", rng)
        if u < 0.75: return self.externa("plantdoc", rng)
        if u < 0.87: return self.externa("imagenette", rng)
        return self.liso(rng)

    def hoja_flavia(self, rng):
        i = rng.choice(self.flavia_seg)
        return np.dstack([self.m["ext_rgb"][i], self.m["ext_alfa"][i]])

    def otro(self, rng):
        """Un ejemplo de 'Otro' y su tipo."""
        u = rng.random()
        if u < 0.34:                                     # otra planta, con el mismo montaje que el mango
            f = self.vacio(rng) if rng.random() < 0.5 else self.uno(rng)
            return componer(self.hoja_flavia(rng), f, False, rng), "flavia_montaje"
        if u < 0.46:                                     # otra planta, foto original (fondo blanco), con zoom al azar
            a = Image.fromarray(np.asarray(self.m["ext_rgb"][rng.choice(self.ids["flavia"])]))
            s = int(LADO * rng.uniform(0.5, 1.0)); x, y = rng.integers(0, LADO - s + 1, 2)
            return a.crop((x, y, x + s, y + s)).resize((LADO, LADO), Image.Resampling.BILINEAR), "flavia"
        if u < 0.68: return Image.fromarray(self.externa("plantdoc", rng)), "plantdoc"
        if u < 0.82: return Image.fromarray(self.externa("imagenette", rng)), "imagenette"
        if u < 0.91: return Image.fromarray(self.externa("dtd", rng)), "dtd"
        if u < 0.97: return Image.fromarray(self.vacio(rng)), "fondo_vacio"
        return Image.fromarray(self.liso(rng)), "liso"


class MangoMontado(Dataset):
    """Fotos de mango; con probabilidad p, la hoja se pega sobre otro fondo.

    fijo=True (val/test): el montaje depende solo de la imagen, así se mide siempre lo mismo.
    """

    def __init__(self, df, fondos, transform, p=P_MONTAJE, fijo=False, root=None):
        self.df, self.fondos, self.tf, self.p, self.fijo = df, fondos, transform, p, fijo
        self.root = root or get_data_root()

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        rng = np.random.default_rng((SEED, int(r.name)) if self.fijo else np.random.randint(2**31))
        if r.seg_ok and rng.random() < self.p:
            im = componer(np.asarray(self.fondos.m["mango_rgba"][int(r.name)]), self.fondos.uno(rng), bool(r.toca), rng)
        else:
            im = Image.open(self.root / r.path).convert("RGB")
        return self.tf(im), int(r.label_idx)


class OtroDataset(Dataset):
    """Ejemplos de 'Otro' generados al vuelo (fijo=True: siempre los mismos)."""

    def __init__(self, n, fondos, transform, fijo=False):
        self.n, self.fondos, self.tf, self.fijo = n, fondos, transform, fijo

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = np.random.default_rng((SEED, 99, i) if self.fijo else np.random.randint(2**31))
        return self.tf(self.fondos.otro(rng)[0]), OTRO


def tabla_mango():
    return pd.read_csv(CACHE / "mango.csv")               # el índice = posición en los memmap


# ------------------------------------------------------------------ 3. Entrenamiento
def loaders_fold(k, cfg, num_workers=4):
    mean, std = get_norm(MODELO)
    tr_tf, ev_tf = get_train_tf(mean=mean, std=std), get_eval_tf(mean=mean, std=std)
    m = tabla_mango()
    tr, va = m[(m.fold >= 0) & (m.fold != k)], m[m.fold == k]
    f_tr, f_va = Fondos("train", tr.index[tr.seg_ok]), Fondos("val", va.index[va.seg_ok])
    train = ConcatDataset([MangoMontado(tr, f_tr, tr_tf), OtroDataset(N_OTRO_EPOCA, f_tr, tr_tf)])
    val = ConcatDataset([MangoMontado(va, f_va, ev_tf, p=0.0, fijo=True),              # foto original
                         MangoMontado(va[va.seg_ok], f_va, ev_tf, p=1.0, fijo=True),     # la misma hoja, otro fondo
                         OtroDataset(400, f_va, ev_tf, fijo=True)])                      # categorías no vistas en train
    cortes = np.cumsum([len(d) for d in val.datasets])
    return _loader(train, True, cfg["batch_size"], num_workers), _loader(val, False, 32, num_workers), cortes


def entrenar():
    cfg = json.load(open(RESULTS_DIR / "swin_t_baseline_metrics.json"))       # los mismos hiperparámetros que la versión 1
    device = get_device()
    sal = RESULTS_DIR / "v2_folds.csv"
    filas = pd.read_csv(sal).to_dict("records") if sal.exists() else []
    for k in range(5):
        if any(f["fold"] == k for f in filas):
            continue
        set_seed()
        tr, va, cortes = loaders_fold(k, cfg)
        modelo = build_model(MODELO, num_classes=len(CLASES), pretrained=True)
        ckpt, t0 = MODELS_DIR / f"swin_t_v2_cv_fold{k}.pt", time.time()
        hist, _ = fit(modelo, tr, va, epochs=cfg["epochs"], lr=cfg["lr"], weight_decay=cfg["weight_decay"], patience=cfg["patience"],
                      ckpt_path=ckpt, accum_steps=cfg["accum_steps"], device=device, verbose=True)
        modelo.load_state_dict(torch.load(ckpt, map_location=device))
        loss, _, p, y = evaluate(modelo, va, nn.CrossEntropyLoss(), device)
        ok = p.argmax(1) == y
        a, b, c = cortes
        filas.append({"fold": k, "val_loss": loss, "acc_original": ok[:a].mean(), "acc_otro_fondo": ok[a:b].mean(),
                      "rechazo_otro": ok[b:c].mean(), "epocas": len(hist["val_loss"]), "minutos": (time.time() - t0) / 60})
        print(filas[-1], flush=True)
        pd.DataFrame(filas).to_csv(sal, index=False)
        del modelo, tr, va
        torch.cuda.empty_cache()


# ------------------------------------------------------------------ 4. Evaluación
class Externas(Dataset):
    """Imágenes externas tal cual (o hojas de Flavia montadas, o fondos de mango sin hoja), siempre las mismas."""

    def __init__(self, tipo, ids, fondos, transform):
        self.tipo, self.ids, self.fondos, self.tf = tipo, np.asarray(ids), fondos, transform

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        j, m = self.ids[i], self.fondos.m
        if self.tipo == "montaje":
            rng = np.random.default_rng((SEED, 7, i))
            im = componer(np.dstack([m["ext_rgb"][j], m["ext_alfa"][j]]), self.fondos.vacio(rng), False, rng)
        else:
            im = Image.fromarray(np.asarray(m["mango_vacio" if self.tipo == "vacio" else "ext_rgb"][j]))
        return self.tf(im), OTRO


def conjuntos_test(transform):
    """{nombre: Dataset} con todo lo que se mide en test (categorías y hojas no vistas al entrenar)."""
    m = tabla_mango()
    te = m[m.parte == "test"]
    f = Fondos("test", te.index[te.seg_ok])
    n = min(N_TEST, *(len(v) for v in f.ids.values()))
    rng = np.random.default_rng(SEED)
    eleg = {k: np.sort(rng.choice(f.ids[k], n, replace=False)) for k in ["flavia", "plantdoc", "imagenette", "dtd"]}
    seg = np.sort(rng.choice(f.flavia_seg, min(n, len(f.flavia_seg)), replace=False))
    vac = np.sort(rng.choice(te.index[te.seg_ok], n, replace=False))
    return {"mango: foto original": MangoMontado(te, f, transform, p=0.0, fijo=True),
            "mango: otro fondo": MangoMontado(te[te.seg_ok], f, transform, p=1.0, fijo=True),
            "Flavia (otras plantas, fondo blanco)": Externas("foto", eleg["flavia"], f, transform),
            "PlantDoc (otras plantas, campo)": Externas("foto", eleg["plantdoc"], f, transform),
            "Imagenette (objetos)": Externas("foto", eleg["imagenette"], f, transform),
            "DTD (texturas)": Externas("foto", eleg["dtd"], f, transform),
            "extra: Flavia sobre fondos de mango": Externas("montaje", seg, f, transform),
            "extra: fondos de mango sin hoja": Externas("vacio", vac, f, transform)}


@torch.no_grad()
def predecir(datasets, ckpts, n_clases, device=None):
    """{nombre: (probabilidades promedio de los checkpoints, etiquetas)}"""
    device = device or get_device()
    acum, ys = {}, {}
    modelo = build_model(MODELO, num_classes=n_clases, pretrained=False).to(device)
    for ck in ckpts:
        modelo.load_state_dict(torch.load(MODELS_DIR / f"{ck}.pt", map_location=device))
        for n, ds in datasets.items():
            # La pérdida no se usa (en la versión 1 no existe la clase 8): solo interesan las probabilidades
            _, _, p, y = evaluate(modelo, _loader(ds, False, 32, 0), lambda out, t: out.new_zeros(()), device)
            acum[n], ys[n] = acum.get(n, 0) + p / len(ckpts), y
    return {n: (acum[n], ys[n]) for n in datasets}


if __name__ == "__main__":
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x1)      # que la PC no se suspenda mientras corre
    {"preparar": preparar, "entrenar": entrenar}[sys.argv[1]]()
