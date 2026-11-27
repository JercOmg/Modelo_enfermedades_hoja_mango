"""Fotos de prueba para la exposición (carpeta "fotos de prueba/").

Tres juegos, todos hechos a partir de fotos que los modelos NO vieron al entrenar:
  1_gan/           una hoja inventada por la GAN para cada clase (el generador solo vio el train);
  2_otro_fondo/    hojas de demo/ (test) recortadas y pegadas sobre otro fondo: el sesgo de captura;
  3_transformadas/ una foto de demo/ girada, oscura, borrosa, en blanco y negro, etc.: robustez.

Después predice cada foto con la versión 1 (8 clases) y la 2 (8 + "Otro") de la aplicación, así se
sabe de antemano qué va a responder cada una. Guarda "fotos de prueba/RESULTADOS.md" y pruebas.csv.
Solo escribe en sus tres subcarpetas: las demás fotos de esa carpeta no se tocan. No entrena ni ajusta nada.

    python -m src.demo_pruebas
"""
import json

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from .gan import load_generator, sample, to_uint8
from .models import build_model, get_norm
from .segment import alfa_suave, mascara_hoja
from .transforms import CenterSquare, get_eval_tf
from .utils import MODELS_DIR, ROOT, SEED, SPLITS_DIR, get_device, set_seed
from .v2 import fondo_vacio

CLASES = list(json.load(open(SPLITS_DIR / "class_to_idx.json")))
ES = {"Anthracnose": "antracnosis", "Bacterial Canker": "cancro bacteriano", "Cutting Weevil": "gorgojo cortador",
      "Die Back": "muerte regresiva", "Gall Midge": "mosquito de las agallas", "Healthy": "hoja sana",
      "Powdery Mildew": "oídio", "Sooty Mould": "fumagina", "Otro": "no la reconozco"}
DEMO = ROOT / "demo"
OUT = ROOT / "fotos de prueba"
LADO = 256


def cuadrado(img, lado=LADO):
    return CenterSquare(lado)(img)


# ------------------------------------------------------------------ 1. GAN
def fotos_gan(device):
    G, _ = load_generator(MODELS_DIR / "gan_cond128_best.pt", device)
    x = to_uint8(sample(G, torch.arange(len(CLASES)), device, seed=SEED))     # una por clase, semilla 42
    fotos = []
    for k, c in enumerate(CLASES):
        im = Image.fromarray(x[k].permute(1, 2, 0).numpy()).resize((LADO, LADO), Image.Resampling.BICUBIC)
        fotos.append(("1_gan", f"gan_{c}.jpg", im, c, f"GAN · {ES[c]}",
                      f"Hoja inventada por la GAN (se le pidió «{ES[c]}»). No existe."))
    del G
    return fotos


# ------------------------------------------------------------------ 2. Otro fondo
def recorte(clase):
    """Hoja de demo/<clase>.jpg (test) con su máscara, en un cuadrado de LADO px."""
    rgb = np.asarray(cuadrado(Image.open(DEMO / f"{clase}.jpg").convert("RGB")))
    mk, info = mascara_hoja(rgb)
    return rgb, mk, info


def papel(rng):
    """Papel blanco algo cálido, con degradado de luz y grano."""
    t = np.linspace(0, 1, LADO)[:, None, None]
    a = np.array([246, 243, 236]) * (1 - 0.08 * t) + rng.normal(0, 3, (LADO, LADO, 3))
    return np.clip(a, 0, 255).astype(np.uint8)


def madera(rng):
    """Mesa de madera: vetas hechas con senos y ruido."""
    y, x = np.mgrid[0:LADO, 0:LADO].astype(np.float32)
    vetas = np.sin(x / 9 + 3 * np.sin(y / 40) + rng.normal(0, 0.15, (LADO, LADO)).cumsum(0) * 0.05)
    base = np.array([128, 84, 50], np.float32)
    a = base * (0.85 + 0.15 * vetas[..., None]) + rng.normal(0, 4, (LADO, LADO, 3))
    return np.clip(a, 0, 255).astype(np.uint8)


def pegar(rgb, mk, fondo):
    al = alfa_suave(mk, 1.2)[..., None]
    return Image.fromarray(np.clip(rgb * al + fondo * (1 - al), 0, 255).astype(np.uint8))


def tela(rng):
    """Tela oscura con grano."""
    return np.clip(np.array([38, 40, 46]) + rng.normal(0, 6, (LADO, LADO, 3)), 0, 255).astype(np.uint8)


def la_hoja(c):
    return "Hoja sana" if c == "Healthy" else f"Hoja con {ES[c]}"


def grilla_fondos(rng):
    """Las 8 hojas de demo/ (test) × 10 fondos: el de cada una de las otras 7 fotos (sin su hoja),
    papel blanco, madera y tela oscura. Devuelve {(hoja, fondo): (imagen, descripción del fondo)}."""
    hojas = {c: recorte(c) for c in CLASES}
    for c, (_, _, info) in hojas.items():
        print(f"  máscara de {c}: área {info['area']:.2f}, contraste {info['contraste']:.1f}, ok={info['ok']}")
    fondos = {c: (fondo_vacio(rgb, mk), f"el fondo de una foto de {ES[c]}") for c, (rgb, mk, _) in hojas.items()}
    fondos |= {"papel": (papel(rng), "papel blanco"), "madera": (madera(rng), "una mesa de madera"),
               "tela": (tela(rng), "tela oscura")}
    return {(h, f): (pegar(rgb, mk, fondo), desc)
            for h, (rgb, mk, info) in hojas.items() if info["ok"]
            for f, (fondo, desc) in fondos.items() if f != h}


# Elegidas DESPUÉS de ver la grilla, para mostrar los dos casos: 2 en las que la versión 1 falla
# (dice la clase del FONDO) y 2 en las que acierta. La tasa honesta es la de toda la grilla.
# (Gorgojo cortador sobre cancro también falla, pero su recorte arrastra un trozo de su foto original.)
ELEGIDAS = [("Gall Midge", "Bacterial Canker"), ("Bacterial Canker", "Anthracnose"),
            ("Healthy", "madera"), ("Anthracnose", "papel")]


CORTO = {"Anthracnose": "antracnosis", "Bacterial Canker": "cancro", "Gall Midge": "Agallas", "Healthy": "Sana",
         "madera": "madera", "papel": "papel"}


def fotos_fondo(grilla):
    fotos = []
    for hoja, fondo in ELEGIDAS:
        im, desc = grilla[(hoja, fondo)]
        archivo = f"{hoja}_sobre_{fondo}.jpg".replace(" ", "_")
        nombre = f"{CORTO[hoja][0].upper() + CORTO[hoja][1:]} sobre " + (
            CORTO[fondo] if fondo in ("madera", "papel") else f"fondo de {CORTO[fondo].lower()}")
        fotos.append(("2_otro_fondo", archivo, im, hoja, nombre,
                      f"{la_hoja(hoja)} (test) pegada sobre {desc}."))
    return fotos


# ------------------------------------------------------------------ 3. Transformaciones
def fotos_transformadas(clase="Anthracnose"):
    im = Image.open(DEMO / f"{clase}.jpg").convert("RGB")
    lado = min(im.size)
    plan = [
        ("girada_90", "Girada 90°", "girada 90°", im.rotate(90, expand=True)),
        ("oscura", "Poca luz", "con poca luz", ImageEnhance.Brightness(im).enhance(0.35)),
        ("borrosa", "Desenfocada", "desenfocada", im.filter(ImageFilter.GaussianBlur(4))),
        ("blanco_y_negro", "Blanco y negro", "en blanco y negro", ImageOps.grayscale(im).convert("RGB")),
        ("baja_resolucion", "32 × 32 píxeles", "a 32 × 32 píxeles",
         cuadrado(im, 32).resize((LADO, LADO), Image.Resampling.NEAREST)),
        ("zoom", "Zoom", "con zoom a la mitad", CenterSquare(LADO)(im.crop(((im.width - lado // 2) // 2, (im.height - lado // 2) // 2,
                                                                         (im.width + lado // 2) // 2, (im.height + lado // 2) // 2)))),
    ]
    return [("3_transformadas", f"{clase}_{n}.jpg", x, clase, corto,
             f"La foto de {ES[clase]} del test, {d}.") for n, corto, d, x in plan]


# ------------------------------------------------------------------ Predicción (las dos versiones de la app)
@torch.no_grad()
def predecir(imgs, run, n_clases, device):
    mean, std = get_norm("swin_t")
    tf = get_eval_tf(mean=mean, std=std)
    x = torch.stack([tf(im) for im in imgs]).to(device)
    m = build_model("swin_t", num_classes=n_clases, pretrained=False).to(device).eval()
    total = torch.zeros(len(imgs), n_clases)
    for k in range(5):
        m.load_state_dict(torch.load(MODELS_DIR / f"{run}_cv_fold{k}.pt", map_location=device))
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            total += m(x).float().softmax(1).cpu()
    del m
    return (total / 5).numpy()


def main():
    set_seed()
    device = get_device()
    rng = np.random.default_rng(SEED)
    clases2 = CLASES + ["Otro"]
    print("Generando fotos…")
    grilla = grilla_fondos(rng)
    fotos = fotos_gan(device) + fotos_fondo(grilla) + fotos_transformadas()

    # Toda la grilla de fondos, para dar la tasa real (no solo las fotos elegidas)
    g1 = predecir([im for im, _ in grilla.values()], "swin_t_baseline", 8, device)
    g2 = predecir([im for im, _ in grilla.values()], "swin_t_v2", 9, device)
    reales = [h for h, _ in grilla]
    ok1 = sum(CLASES[a.argmax()] == r for a, r in zip(g1, reales))
    ok2 = sum(clases2[b.argmax()] == r for b, r in zip(g2, reales))
    duda1 = sum(CLASES[a.argmax()] == r and a.max() < 0.9 for a, r in zip(g1, reales))
    duda2 = sum(clases2[b.argmax()] == r and b.max() < 0.9 for b, r in zip(g2, reales))
    fondo_clase = sum(CLASES[a.argmax()] == f for a, (h, f) in zip(g1, grilla) if CLASES[a.argmax()] != h)
    resumen_grilla = (f"En la grilla completa ({len(grilla)} combinaciones: 8 hojas × 10 fondos), la versión 1 acierta "
                      f"{ok1} (en {duda1} con menos de 90 % de confianza) y la versión 2 acierta {ok2} (en {duda2} con "
                      f"menos de 90 %). De los {len(grilla) - ok1} errores de la versión 1, {fondo_clase} dicen la clase "
                      f"del fondo. Es una prueba chica (una hoja por clase, fondos del mismo dataset o hechos a mano): "
                      f"la medida completa (596 hojas "
                      f"de test, versión 1: 75,3 %; versión 2: 99,5 %) está en `notebooks/v2_evaluacion.ipynb`.")
    print(resumen_grilla)

    imgs = [f[2] for f in fotos]
    p1 = predecir(imgs, "swin_t_baseline", 8, device)
    p2 = predecir(imgs, "swin_t_v2", 9, device)

    filas, meta = [], {}
    for (carpeta, archivo, im, real, nombre, desc), a, b in zip(fotos, p1, p2):
        (OUT / carpeta).mkdir(parents=True, exist_ok=True)
        im.save(OUT / carpeta / archivo, quality=95)
        ruta = f"{carpeta}/{archivo}"
        meta[ruta] = {"real": real, "nombre": nombre, "descripcion": desc}
        v1, v2 = CLASES[a.argmax()], clases2[b.argmax()]
        filas.append({"foto": ruta, "qué es": desc, "real": real,
                      "v1": v1, "v1_conf": a.max(), "v2": v2, "v2_conf": b.max()})
    df = pd.DataFrame(filas)
    df.to_csv(OUT / "pruebas.csv", index=False)

    def celda(c, p, real):
        marca = "✅" if c == real else ("❔" if c == "Otro" else "❌")
        aviso = " (dudosa)" if p < 0.9 else ""
        return f"{marca} {ES[c]} {p:.0%}{aviso}"

    titulos = {"1_gan": "1. Hojas inventadas por la GAN", "2_otro_fondo": "2. Hojas del test sobre otro fondo",
               "3_transformadas": "3. Una foto del test, transformada"}
    md = ["# Fotos de prueba para la exposición", "",
          "Generadas con `python -m src.demo_pruebas` (semilla 42). Ninguna la vieron los modelos al entrenar.",
          "Se prueban arrastrándolas a la app. Resultado de cada versión (✅ acierta, ❌ falla,",
          "❔ «No la reconozco»; *dudosa* = confianza menor a 90 %, la app dice «No estoy seguro»):", ""]
    notas = {"1_gan": "La GAN se entrenó solo con el train. Que el clasificador reconozca la clase pedida indica que la GAN "
                      "aprendió rasgos de cada enfermedad (o de su fondo: el sesgo de captura también está en el train).",
             "2_otro_fondo": "Se eligieron después de ver los resultados, para mostrar un fallo y un acierto. " + resumen_grilla,
             "3_transformadas": "El augmentation del entrenamiento solo incluía volteos, giros de hasta 20°, recortes "
                                "y cambios leves de color: ninguna de estas fotos sale de él tal cual."}
    for carpeta, g in df.groupby(df.foto.str.split("/").str[0]):
        md += [f"## {titulos[carpeta]}", "", notas[carpeta], "",
               "| Foto | Qué es | Versión 1 | Versión 2 |", "|---|---|---|---|"]
        for r in g.itertuples():
            md.append(f"| `{r.foto.split('/')[1]}` | {meta[r.foto]['descripcion']} | {celda(r.v1, r.v1_conf, r.real)} | {celda(r.v2, r.v2_conf, r.real)} |")
        md.append("")
    previo = OUT / "RESULTADOS.md"                  # se conserva la sección 4 (fotos de internet, 4_internet/)
    resto = previo.read_text(encoding="utf-8-sig").partition("\n## 4. ")[1:] if previo.exists() else ("", "")
    previo.write_text("\n".join(md) + "".join(resto), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
