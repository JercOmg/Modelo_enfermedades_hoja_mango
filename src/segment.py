"""Separa la hoja del fondo en fotos con fondo liso (para la versión 2 del modelo).

No usa redes: el fondo se modela con una superficie suave de color ajustada a los bordes de la
foto (sirve para fondos blancos, celestes o con viñeta oscura), y la hoja es lo que se aparta de
esa superficie. Solo se usa para FABRICAR fotos con otros fondos; si la máscara no es confiable,
la foto se descarta para ese uso (nunca se descarta del entrenamiento normal).
"""
import numpy as np
from scipy import ndimage as ndi


def rgb_a_lab(rgb):
    """RGB uint8 -> CIELab (float). En Lab, las distancias se parecen a las que ve una persona."""
    c = rgb.astype(np.float32) / 255
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    xyz = c @ np.array([[0.4124, 0.2126, 0.0193], [0.3576, 0.7152, 0.1192], [0.1805, 0.0722, 0.9505]], np.float32)
    xyz = xyz / np.array([0.9505, 1.0, 1.089], np.float32)
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def _otsu(v, bins=256):
    """Umbral de Otsu: separa los valores en dos grupos lo más distintos posible."""
    h, e = np.histogram(v, bins)
    c = (e[:-1] + e[1:]) / 2
    w0, w1 = np.cumsum(h), np.cumsum(h[::-1])[::-1]
    m0 = np.cumsum(h * c) / np.maximum(w0, 1)
    m1 = (np.cumsum((h * c)[::-1]) / np.maximum(w1[::-1], 1))[::-1]
    return c[np.argmax(w0[:-1] * w1[1:] * (m0[:-1] - m1[1:]) ** 2)]


def mascara_hoja(rgb, peso_luz=0.5):
    """Máscara booleana de la hoja (H×W) y un diccionario con medidas de confianza.

    1. Superficie cuadrática del fondo por canal Lab, ajustada a un marco del borde y refinada
       descartando lo que no encaja (la hoja puede tocar el borde).
    2. Distancia de cada píxel al fondo (la luz pesa menos que el color, por las sombras).
    3. Umbral de Otsu + limpieza: se quitan puntitos y se rellenan huecos.
    """
    h, w = rgb.shape[:2]
    lab = rgb_a_lab(ndi.gaussian_filter(rgb.astype(np.float32), (1, 1, 0)).clip(0, 255))
    yy, xx = np.mgrid[-1:1:h * 1j, -1:1:w * 1j]
    A = np.stack([np.ones_like(xx), xx, yy, xx * yy, xx ** 2, yy ** 2], -1).reshape(-1, 6)
    L = lab.reshape(-1, 3)
    m = max(4, int(0.08 * min(h, w)))
    marco = np.zeros((h, w), bool)
    marco[:m], marco[-m:], marco[:, :m], marco[:, -m:] = True, True, True, True
    uso = marco.ravel().copy()
    # Arranque robusto: los píxeles del marco cercanos al color más frecuente del marco
    med = np.median(L[uso], 0)
    d0 = np.linalg.norm(L - med, axis=1)
    uso &= d0 <= np.quantile(d0[uso], 0.7)
    pesos = np.array([peso_luz, 1.0, 1.0], np.float32)
    for _ in range(4):
        coef, *_ = np.linalg.lstsq(A[uso], L[uso], rcond=None)
        d = np.sqrt((((L - A @ coef) * pesos) ** 2).sum(1))
        ruido = np.median(d[uso]) + 1e-3
        uso = d < 3.5 * ruido                       # se suma todo el fondo que encaja, no solo el marco
        if uso.sum() < 200:
            break
    d = d.reshape(h, w)
    umbral = max(_otsu(np.minimum(d, np.quantile(d, 0.99))) * 0.75, 5.0)
    mk = ndi.binary_opening(d > umbral, iterations=1)
    mk = ndi.binary_closing(np.pad(mk, 6), iterations=2)[6:-6, 6:-6]
    # Se rellenan los huecos de la hoja (lesiones claras), pero no los que son fondo entre ramitas
    et, n = ndi.label(ndi.binary_fill_holes(mk) & ~mk)
    for i in range(1, n + 1):
        hueco = et == i
        if d[hueco].mean() > 0.6 * umbral or hueco.sum() < 0.0008 * h * w:
            mk |= hueco
    et, n = ndi.label(mk)
    if n:
        tam = ndi.sum(mk, et, range(1, n + 1))
        mk = np.isin(et, 1 + np.flatnonzero(tam >= max(0.1 * tam.max(), 60)))
    area = mk.mean()
    contraste = float(d[mk].mean() / (d[~mk].mean() + 1e-3)) if 0 < area < 1 else 0.0
    fondo_marco = 1 - mk[marco].mean()              # cuánto del marco quedó como fondo
    return mk, {"area": float(area), "contraste": contraste, "fondo_marco": float(fondo_marco),
                "ok": bool(0.03 <= area <= 0.75 and contraste >= 3.0 and fondo_marco >= 0.35)}


def alfa_suave(mk, sigma=1.0):
    """Borde difuminado para que el recorte no deje un contorno duro (que delataría el montaje)."""
    return np.clip(ndi.gaussian_filter(ndi.binary_erosion(mk).astype(np.float32), sigma), 0, 1)
