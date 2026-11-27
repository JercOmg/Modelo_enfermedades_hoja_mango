"""GAN condicional para aumento de datos (Tema 1). Se entrena SOLO con train.

Arquitectura tipo BigGAN/SNGAN a 128x128, pensada para pocos datos (≈ 350 fotos por clase):
- Generador (G) con BatchNorm condicional: la clase modula la escala y el desplazamiento de cada capa.
- Discriminador (D) con proyección (Miyato & Koyama, 2018): además de "¿real o falsa?", compara
  sus características con un vector propio de la clase pedida.
- Normalización espectral en ambas redes: limita cuánto puede cambiar la salida (estabiliza).
- Pérdida hinge y tasas de aprendizaje distintas para G y D (TTUR).
- DiffAugment (Zhao et al., 2020): aumentos diferenciables aplicados a TODAS las imágenes que ve D
  (reales y falsas). Sin esto, con 2.785 fotos D las memoriza y G deja de aprender.
- EMA del generador: un promedio móvil de los pesos de G da muestras más estables.
"""
import copy
import sys
import time
from datetime import datetime, timedelta
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy import linalg
from torch.nn.utils.parametrizations import spectral_norm as SN
from torchvision.utils import save_image

from .transforms import CenterSquare
from .utils import SEED, get_data_root


# ----------------------------------------------------------------------------- datos
def load_images(df, img_size=128, data_root=None):
    """Carga todas las imágenes del DataFrame (recorte cuadrado central a img_size) como uint8 N×3×H×W.
    2.785 imágenes de 128×128 ocupan solo 137 MB, así que se tienen todas en la GPU."""
    root = Path(data_root) if data_root else get_data_root()
    crop = CenterSquare(img_size)
    imgs = [np.asarray(crop(Image.open(root / p).convert("RGB"))) for p in df.path]
    x = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).contiguous()
    return x, torch.as_tensor(df.label_idx.to_numpy().copy(), dtype=torch.long)


def to_float(x):
    """uint8 [0, 255] → float [-1, 1] (la salida tanh del generador usa el mismo rango)."""
    return x.float().div(127.5).sub(1)


def random_flip(x):
    """Volteo horizontal y vertical al azar (las hojas no tienen orientación fija)."""
    b = x.size(0)
    x = torch.where(torch.rand(b, 1, 1, 1, device=x.device) < 0.5, x.flip(3), x)
    return torch.where(torch.rand(b, 1, 1, 1, device=x.device) < 0.5, x.flip(2), x)


# ----------------------------------------------------------------------------- DiffAugment
def _color(x):
    b = x.size(0)
    x = x + (torch.rand(b, 1, 1, 1, device=x.device) - 0.5)                         # brillo
    m = x.mean(dim=1, keepdim=True)
    x = (x - m) * (torch.rand(b, 1, 1, 1, device=x.device) * 2) + m                 # saturación
    m = x.mean(dim=[1, 2, 3], keepdim=True)
    return (x - m) * (torch.rand(b, 1, 1, 1, device=x.device) + 0.5) + m           # contraste


def _translation(x, ratio=0.125):
    """Desplaza cada imagen hasta ±12,5 % (rellena con negro)."""
    b, _, h, w = x.shape
    sh, sw = int(h * ratio + 0.5), int(w * ratio + 0.5)
    tx = torch.randint(-sh, sh + 1, (b, 1, 1), device=x.device)
    ty = torch.randint(-sw, sw + 1, (b, 1, 1), device=x.device)
    gb, gx, gy = torch.meshgrid(torch.arange(b, device=x.device), torch.arange(h, device=x.device),
                                torch.arange(w, device=x.device), indexing="ij")
    gx = torch.clamp(gx + tx + 1, 0, h + 1)
    gy = torch.clamp(gy + ty + 1, 0, w + 1)
    x_pad = F.pad(x, [1, 1, 1, 1])
    return x_pad.permute(0, 2, 3, 1)[gb, gx, gy].permute(0, 3, 1, 2)


def _cutout(x, ratio=0.5):
    """Borra un cuadrado al azar de la mitad del lado."""
    b, _, h, w = x.shape
    ch, cw = int(h * ratio + 0.5), int(w * ratio + 0.5)
    ox = torch.randint(0, h + (1 - ch % 2), (b, 1, 1), device=x.device)
    oy = torch.randint(0, w + (1 - cw % 2), (b, 1, 1), device=x.device)
    gb, gx, gy = torch.meshgrid(torch.arange(b, device=x.device), torch.arange(ch, device=x.device),
                                torch.arange(cw, device=x.device), indexing="ij")
    gx = torch.clamp(gx + ox - ch // 2, 0, h - 1)
    gy = torch.clamp(gy + oy - cw // 2, 0, w - 1)
    mask = torch.ones(b, h, w, device=x.device)
    mask[gb, gx, gy] = 0
    return x * mask.unsqueeze(1)


_AUG = {"color": _color, "translation": _translation, "cutout": _cutout}


def diff_augment(x, policy="color,translation,cutout"):
    """Aumentos DIFERENCIABLES: el gradiente pasa a través de ellos hasta el generador."""
    for p in filter(None, policy.split(",")):
        x = _AUG[p](x)
    return x.contiguous()


# ----------------------------------------------------------------------------- bloques
class CondBatchNorm(nn.Module):
    """BatchNorm sin parámetros propios; la escala y el desplazamiento salen de (z, clase)."""

    def __init__(self, ch, cond_dim):
        super().__init__()
        self.bn = nn.BatchNorm2d(ch, affine=False)
        self.gain = SN(nn.Linear(cond_dim, ch, bias=False))
        self.bias = SN(nn.Linear(cond_dim, ch, bias=False))

    def forward(self, x, c):
        return self.bn(x) * (1 + self.gain(c)[:, :, None, None]) + self.bias(c)[:, :, None, None]


class SelfAttention(nn.Module):
    """Auto-atención (SAGAN): cada píxel puede mirar a toda la imagen (forma global de la hoja).
    gamma empieza en 0, así al principio el bloque no hace nada y la atención se aprende de a poco."""

    def __init__(self, ch):
        super().__init__()
        self.theta = SN(nn.Conv2d(ch, ch // 8, 1, bias=False))
        self.phi = SN(nn.Conv2d(ch, ch // 8, 1, bias=False))
        self.g = SN(nn.Conv2d(ch, ch // 2, 1, bias=False))
        self.o = SN(nn.Conv2d(ch // 2, ch, 1, bias=False))
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        b, c, h, w = x.shape
        theta = self.theta(x).flatten(2)                              # B × C/8 × HW
        phi = F.max_pool2d(self.phi(x), 2).flatten(2)                 # B × C/8 × HW/4
        g = F.max_pool2d(self.g(x), 2).flatten(2)                     # B × C/2 × HW/4
        attn = torch.softmax(theta.transpose(1, 2) @ phi, dim=-1)     # B × HW × HW/4
        o = (g @ attn.transpose(1, 2)).view(b, c // 2, h, w)
        return x + self.gamma * self.o(o)


class GBlock(nn.Module):
    """Bloque residual del generador: duplica la resolución."""

    def __init__(self, cin, cout, cond_dim):
        super().__init__()
        self.bn1, self.bn2 = CondBatchNorm(cin, cond_dim), CondBatchNorm(cout, cond_dim)
        self.conv1 = SN(nn.Conv2d(cin, cout, 3, 1, 1))
        self.conv2 = SN(nn.Conv2d(cout, cout, 3, 1, 1))
        self.skip = SN(nn.Conv2d(cin, cout, 1))

    def forward(self, x, c):
        h = F.interpolate(F.relu(self.bn1(x, c)), scale_factor=2)
        h = self.conv2(F.relu(self.bn2(self.conv1(h), c)))
        return h + self.skip(F.interpolate(x, scale_factor=2))


class DBlock(nn.Module):
    """Bloque residual del discriminador: reduce la resolución a la mitad (si down=True)."""

    def __init__(self, cin, cout, down=True, preact=True):
        super().__init__()
        self.conv1 = SN(nn.Conv2d(cin, cout, 3, 1, 1))
        self.conv2 = SN(nn.Conv2d(cout, cout, 3, 1, 1))
        self.skip = SN(nn.Conv2d(cin, cout, 1)) if (cin != cout or down) else None
        self.down, self.preact = down, preact

    def forward(self, x):
        h = F.relu(x) if self.preact else x          # el primer bloque recibe la imagen: sin ReLU
        h = self.conv2(F.relu(self.conv1(h)))
        if self.down:
            h = F.avg_pool2d(h, 2)
        s = x
        if self.skip is not None:
            s = self.skip(s)
        if self.down:
            s = F.avg_pool2d(s, 2)
        return h + s


# ----------------------------------------------------------------------------- redes
G_CHS = (512, 512, 256, 128, 64, 32)    # canales del generador en 4, 8, 16, 32, 64 y 128 px
D_CHS = (32, 64, 128, 256, 512, 512)    # canales del discriminador en 64, 32, 16, 8, 4 y 4 px


class Generator(nn.Module):
    """z (ruido) + clase → imagen 128×128. Resoluciones: 4 → 8 → 16 → 32 (atención) → 64 → 128.
    Muchos canales en baja resolución (forma global, cómputo barato) y pocos en alta (cómputo caro)."""

    def __init__(self, n_classes=8, z_dim=128, chs=G_CHS, emb_dim=128):
        super().__init__()
        self.z_dim = z_dim
        self.embed = nn.Embedding(n_classes, emb_dim)
        cond_dim = z_dim + emb_dim
        self.fc = SN(nn.Linear(z_dim, 4 * 4 * chs[0]))
        self.blocks = nn.ModuleList([GBlock(chs[i], chs[i + 1], cond_dim) for i in range(5)])
        self.attn = SelfAttention(chs[3])
        self.out = nn.Sequential(nn.BatchNorm2d(chs[-1]), nn.ReLU(),
                                 SN(nn.Conv2d(chs[-1], 3, 3, 1, 1)), nn.Tanh())

    def forward(self, z, y):
        c = torch.cat([z, self.embed(y)], dim=1)     # condición: ruido + clase
        h = self.fc(z).view(z.size(0), -1, 4, 4)
        for i, blk in enumerate(self.blocks):
            h = blk(h, c)
            if i == 2:                               # 32×32
                h = self.attn(h)
        return self.out(h)


class Discriminator(nn.Module):
    """Imagen + clase → puntaje (alto = real). Resoluciones: 128 → 64 → 32 (atención) → 16 → 8 → 4."""

    def __init__(self, n_classes=8, chs=D_CHS):
        super().__init__()
        chs = [3] + list(chs)
        self.blocks = nn.ModuleList([DBlock(chs[i], chs[i + 1], down=i < 5, preact=i > 0) for i in range(6)])
        self.attn = SelfAttention(chs[2])
        self.linear = SN(nn.Linear(chs[-1], 1))
        self.embed = SN(nn.Embedding(n_classes, chs[-1]))

    def forward(self, x, y):
        h = x
        for i, blk in enumerate(self.blocks):
            h = blk(h)
            if i == 1:                               # 32×32
                h = self.attn(h)
        h = F.relu(h).sum(dim=[2, 3])                # vector de características
        # puntaje "real/falsa" + proyección: ¿coinciden las características con la clase pedida?
        return self.linear(h).squeeze(1) + (self.embed(y) * h).sum(dim=1)


# ----------------------------------------------------------------------------- EMA y muestreo
@torch.no_grad()
def ema_update(g_ema, g, decay):
    for pe, p in zip(g_ema.parameters(), g.parameters()):
        pe.lerp_(p, 1 - decay)                       # pe = decay·pe + (1 − decay)·p
    for be, b in zip(g_ema.buffers(), g.buffers()):  # vectores de la norma espectral y BatchNorm
        be.copy_(b)


@torch.no_grad()
def standing_stats(G, n_classes, device, n_batches=16, batch=64, seed=SEED):
    """Recalcula las estadísticas de BatchNorm del generador EMA (como BigGAN). Las copiadas de G
    corresponden a otros pesos; también ajusta los vectores de la norma espectral."""
    for m in G.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.reset_running_stats()
            m.momentum = None                        # promedio acumulado de todos los batches
    gen = torch.Generator(device=device).manual_seed(seed)
    G.train()
    for _ in range(n_batches):
        y = torch.randint(0, n_classes, (batch,), device=device, generator=gen)
        G(torch.randn(batch, G.z_dim, device=device, generator=gen), y)
    G.eval()


@torch.no_grad()
def sample(G, labels, device, batch=64, seed=SEED, truncation=None):
    """Genera una imagen por etiqueta (float en [-1, 1], en CPU). Misma semilla → mismas imágenes.
    truncation: si se da, el ruido se recorta a ±truncation (más calidad, menos diversidad)."""
    gen = torch.Generator(device=device).manual_seed(seed)
    out = []
    for i in range(0, len(labels), batch):
        y = labels[i:i + batch].to(device)
        z = torch.randn(len(y), G.z_dim, device=device, generator=gen)
        if truncation:
            z = z.clamp(-truncation, truncation)
        out.append(G(z, y).float().cpu())
    return torch.cat(out)


def to_uint8(x):
    """float [-1, 1] → uint8 [0, 255]."""
    return ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)


# ----------------------------------------------------------------------------- métricas
class InceptionFeatures:
    """Características de 2.048 dimensiones de Inception-v3 (ImageNet) para FID y KID.
    Ojo: se usan los pesos de torchvision vía timm, no los de TensorFlow del FID "oficial";
    los valores sirven para comparar entre sí, no con los de los papers."""

    def __init__(self, device):
        import timm
        self.net = timm.create_model("inception_v3.tv_in1k", pretrained=True, num_classes=0).eval().to(device)
        cfg = self.net.pretrained_cfg
        self.mean = torch.tensor(cfg["mean"], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(cfg["std"], device=device).view(1, 3, 1, 1)
        self.device = device

    @torch.no_grad()
    def __call__(self, x, batch=32):
        """x: uint8 [0, 255] o float [-1, 1], N×3×H×W."""
        feats = []
        for i in range(0, len(x), batch):
            b = x[i:i + batch].to(self.device)
            b = b.float() / 255 if b.dtype == torch.uint8 else (b.float() + 1) / 2
            b = F.interpolate(b, size=(299, 299), mode="bilinear", align_corners=False)
            feats.append(self.net((b - self.mean) / self.std).double().cpu())
        return torch.cat(feats).numpy()


def fid(f1, f2):
    """Fréchet Inception Distance: distancia entre dos gaussianas ajustadas a las características.
    0 = distribuciones idénticas. Tiene sesgo con pocas muestras: comparar siempre con el mismo n."""
    mu1, mu2 = f1.mean(0), f2.mean(0)
    s1, s2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
    covmean = linalg.sqrtm(s1 @ s2).real
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * covmean))


def kid(f1, f2, n_subsets=50, subset_size=1000, seed=SEED):
    """Kernel Inception Distance (MMD² con kernel polinómico). Sin sesgo: mejor que FID con pocas
    imágenes (p. ej. ~350 por clase). Devuelve (media, desviación) sobre subconjuntos."""
    rng = np.random.default_rng(seed)
    d, m = f1.shape[1], min(subset_size, len(f1), len(f2))
    vals = []
    for _ in range(n_subsets):
        x = f1[rng.choice(len(f1), m, replace=False)]
        y = f2[rng.choice(len(f2), m, replace=False)]
        kxx, kyy, kxy = (x @ x.T / d + 1) ** 3, (y @ y.T / d + 1) ** 3, (x @ y.T / d + 1) ** 3
        vals.append((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
                    - 2 * kxy.mean())
    return float(np.mean(vals)), float(np.std(vals))


# ----------------------------------------------------------------------------- entrenamiento
@dataclass
class GANConfig:
    n_classes: int = 8
    z_dim: int = 128
    g_chs: tuple = G_CHS
    d_chs: tuple = D_CHS
    batch_size: int = 32
    lr_g: float = 1e-4
    lr_d: float = 4e-4               # TTUR: D aprende 4 veces más rápido que G...
    d_steps: int = 1                 # ...así basta 1 paso de D por paso de G (como SAGAN)
    ema_decay: float = 0.999
    diffaug: str = "color,translation,cutout"
    max_iters: int = 1_000_000       # tope muy alto: en la práctica se detiene por la parada temprana (FID)
    eval_every: int = 2_500
    n_eval: int = 2_800              # imágenes generadas para FID/KID (≈ tamaño del train)
    patience: int = 12               # 12 evaluaciones (30 mil iteraciones) sin mejorar el FID → parar
    log_every: int = 100


def train_gan(x_real, y_real, cfg: GANConfig, name, models_dir, results_dir, inception, real_feats,
              device, verbose=True, deadline=None):
    """Entrena la GAN y guarda checkpoints. Si se interrumpe, al volver a llamarla CONTINÚA
    desde el último checkpoint. Elige el generador EMA con menor FID contra el train real.

    Archivos: models/<name>_last.pt (todo, para reanudar), models/<name>_best.pt (G EMA),
    results/<name>_log.csv (pérdidas), results/<name>_eval.csv (FID/KID),
    results/<name>_progreso/iter_XXXXXX.png (muestras fijas en cada evaluación).
    deadline: hora límite (datetime). Al llegar, hace una última evaluación, guarda y se detiene;
    luego se puede reanudar llamando de nuevo a la función.
    """
    models_dir, results_dir = Path(models_dir), Path(results_dir)
    last_path, best_path = models_dir / f"{name}_last.pt", models_dir / f"{name}_best.pt"
    prog_dir = results_dir / f"{name}_progreso"
    prog_dir.mkdir(parents=True, exist_ok=True)

    G = Generator(cfg.n_classes, cfg.z_dim, cfg.g_chs).to(device)
    D = Discriminator(cfg.n_classes, cfg.d_chs).to(device)
    G_ema = copy.deepcopy(G).eval()
    opt_g = torch.optim.Adam(G.parameters(), lr=cfg.lr_g, betas=(0.0, 0.999), eps=1e-6)
    opt_d = torch.optim.Adam(D.parameters(), lr=cfg.lr_d, betas=(0.0, 0.999), eps=1e-6)
    st = {"it": 0, "best_fid": float("inf"), "best_it": 0, "sin_mejorar": 0,
          "parada_temprana": False, "log": [], "evals": [], "minutos": 0.0}

    if last_path.exists():                           # reanudar
        ck = torch.load(last_path, map_location=device, weights_only=False)
        G.load_state_dict(ck["G"]); D.load_state_dict(ck["D"]); G_ema.load_state_dict(ck["G_ema"])
        opt_g.load_state_dict(ck["opt_g"]); opt_d.load_state_dict(ck["opt_d"])
        st = ck["state"]
        torch.set_rng_state(ck["rng_cpu"].cpu()); torch.cuda.set_rng_state(ck["rng_cuda"].cpu())
        if verbose:
            print(f"Reanudando desde la iteración {st['it']} (mejor FID {st['best_fid']:.1f} en {st['best_it']})")
    if st["parada_temprana"] or st["it"] >= cfg.max_iters:
        if verbose:
            print(f"El entrenamiento ya había terminado en la iteración {st['it']} "
                  f"(mejor FID {st['best_fid']:.2f} en la iteración {st['best_it']}).")
        return st

    x_real, y_real = x_real.to(device), y_real.to(device)
    n, B = len(x_real), cfg.batch_size
    fixed_labels = torch.arange(cfg.n_classes).repeat_interleave(8)   # 8 muestras fijas por clase
    eval_labels = torch.arange(cfg.n_eval) % cfg.n_classes
    acc, t0 = {"loss_d": 0.0, "loss_g": 0.0, "d_real": 0.0, "d_fake": 0.0}, time.time()

    def guardar_last():
        torch.save({"G": G.state_dict(), "D": D.state_dict(), "G_ema": G_ema.state_dict(),
                    "opt_g": opt_g.state_dict(), "opt_d": opt_d.state_dict(), "state": st,
                    "cfg": asdict(cfg), "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state()},
                   last_path)

    while st["it"] < cfg.max_iters:
        G.train(); D.train()
        # ---- 1) Discriminador: reales → puntaje alto, falsas → puntaje bajo (hinge)
        D.requires_grad_(True)
        for _ in range(cfg.d_steps):
            idx = torch.randint(0, n, (B,), device=device)
            real, y = random_flip(to_float(x_real[idx])), y_real[idx]
            with torch.no_grad():
                fake = G(torch.randn(B, cfg.z_dim, device=device), y)
            # reales y falsas en una sola pasada de D (más eficiente en la GPU)
            out = D(diff_augment(torch.cat([real, fake]), cfg.diffaug), torch.cat([y, y]))
            d_real, d_fake = out[:B], out[B:]
            loss_d = F.relu(1 - d_real).mean() + F.relu(1 + d_fake).mean()
            opt_d.zero_grad(set_to_none=True)
            loss_d.backward()
            opt_d.step()
        # ---- 2) Generador: que D le dé puntaje alto a sus imágenes
        D.requires_grad_(False)
        y = y_real[torch.randint(0, n, (B,), device=device)]
        fake = G(torch.randn(B, cfg.z_dim, device=device), y)
        loss_g = -D(diff_augment(fake, cfg.diffaug), y).mean()
        opt_g.zero_grad(set_to_none=True)
        loss_g.backward()
        opt_g.step()
        ema_update(G_ema, G, cfg.ema_decay)
        st["it"] += 1

        acc["loss_d"] += loss_d.item(); acc["loss_g"] += loss_g.item()
        acc["d_real"] += d_real.mean().item(); acc["d_fake"] += d_fake.mean().item()
        if st["it"] % cfg.log_every == 0:
            st["log"].append({"it": st["it"], **{k: v / cfg.log_every for k, v in acc.items()},
                              "minutos": st["minutos"] + (time.time() - t0) / 60})
            acc = dict.fromkeys(acc, 0.0)

        if st["it"] % 1_000 == 0 and st["it"] % cfg.eval_every != 0:
            st["minutos"] += (time.time() - t0) / 60     # checkpoint frecuente por si se apaga la PC
            t0 = time.time()
            guardar_last()

        se_acabo_el_tiempo = deadline is not None and st["it"] % cfg.log_every == 0 and datetime.now() >= deadline
        if st["it"] % cfg.eval_every == 0 or st["it"] == cfg.max_iters or se_acabo_el_tiempo:
            st["minutos"] += (time.time() - t0) / 60
            t0 = time.time()
            standing_stats(G_ema, cfg.n_classes, device)
            save_image((sample(G_ema, fixed_labels, device, seed=0) + 1) / 2,
                       prog_dir / f"iter_{st['it']:06d}.png", nrow=8)
            fake_feats = inception(sample(G_ema, eval_labels, device))
            f, (k, k_std) = fid(real_feats, fake_feats), kid(real_feats, fake_feats)
            mejora = f < st["best_fid"]
            if mejora:
                st.update(best_fid=f, best_it=st["it"], sin_mejorar=0)
                torch.save({"G_ema": G_ema.state_dict(), "cfg": asdict(cfg), "it": st["it"], "fid": f}, best_path)
            else:
                st["sin_mejorar"] += 1
            st["evals"].append({"it": st["it"], "fid": f, "kid": k, "kid_std": k_std,
                                "minutos": st["minutos"] + (time.time() - t0) / 60})
            if st["sin_mejorar"] >= cfg.patience:      # el FID dejó de mejorar: parar
                st["parada_temprana"] = True
            guardar_last()
            pd.DataFrame(st["log"]).to_csv(results_dir / f"{name}_log.csv", index=False)
            pd.DataFrame(st["evals"]).to_csv(results_dir / f"{name}_eval.csv", index=False)
            if verbose:
                estado = "MEJOR" if mejora else f"sin mejorar {st['sin_mejorar']}/{cfg.patience}"
                print(f"it {st['it']:6d} | FID {f:7.2f} | KID {k * 1e3:6.2f}e-3 | {estado} | "
                      f"{st['minutos']:.0f} min", flush=True)
            t0 = time.time()
            if st["parada_temprana"]:
                break
            if se_acabo_el_tiempo:
                print(f"Hora límite alcanzada ({deadline:%H:%M}). Checkpoint guardado en la iteración "
                      f"{st['it']}; para continuar: python -m src.gan", flush=True)
                break
    return st


def load_generator(path, device):
    """Carga el generador EMA guardado (con sus estadísticas de BatchNorm ya calculadas)."""
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ck["cfg"]
    G = Generator(cfg["n_classes"], cfg["z_dim"], tuple(cfg["g_chs"])).to(device)
    G.load_state_dict(ck["G_ema"])
    return G.eval(), ck


# ----------------------------------------------------------------------------- uso desde la terminal
GAN_NAME = "gan_cond128"


def main():
    """Entrenamiento completo (largo). Se puede cortar y relanzar: continúa donde quedó.
    Uso:  python -m src.gan               (hasta terminar)
          python -m src.gan --hasta 06:40  (se detiene a esa hora, guardando todo)"""
    import argparse
    from .utils import MODELS_DIR, RESULTS_DIR, SPLITS_DIR, get_device, set_seed
    parser = argparse.ArgumentParser()
    parser.add_argument("--hasta", help="hora límite HH:MM (si ya pasó hoy, se toma la de mañana)")
    args = parser.parse_args()
    deadline = None
    if args.hasta:
        h, m = map(int, args.hasta.split(":"))
        deadline = datetime.now().replace(hour=h, minute=m, second=0, microsecond=0)
        if deadline <= datetime.now():
            deadline += timedelta(days=1)
        print(f"Se detendrá a las {deadline:%d/%m %H:%M}", flush=True)
    if sys.platform == "win32":
        # Pide a Windows que no suspenda la PC mientras este proceso corre (no cambia la configuración;
        # el pedido se libera solo al terminar el proceso). Cerrar la tapa la suspende igual.
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    set_seed()
    device = get_device()
    df = pd.read_csv(SPLITS_DIR / "train.csv")          # SOLO train: val y test nunca se usan aquí
    x, y = load_images(df)
    inception = InceptionFeatures(device)
    real_feats = inception(x)
    cfg = GANConfig()
    print(f"Imágenes de train: {len(x)} | {cfg}", flush=True)
    train_gan(x, y, cfg, GAN_NAME, MODELS_DIR, RESULTS_DIR, inception, real_feats, device, deadline=deadline)


if __name__ == "__main__":
    main()
