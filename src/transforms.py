"""Preprocesamiento: recorte cuadrado central a 224x224 + normalización. Augmentation SOLO en train."""
from PIL import Image
from torchvision import transforms

IMG_SIZE = 224
# Media y desviación de ImageNet: la usan ResNet50, EfficientNetB0, DenseNet121 y Swin-T.
# ViT-B/16 usa (0.5, 0.5, 0.5): cada notebook la toma con src.models.get_norm(nombre).
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


class CenterSquare:
    """Recorta el cuadrado central (lado = lado menor) y lo redimensiona a `size`.

    El formato de la foto (320x240, 240x320 o 240x240) depende de la clase en este
    dataset. Con Resize((224, 224)) la foto se deformaba y con relleno quedaban
    franjas: en ambos casos la red podía "leer" el formato. Al recortar un cuadrado
    todas las imágenes quedan iguales en forma y sin deformar. Costo: en fotos
    rectangulares se pierde un poco de cada lado (puntas de hojas muy alargadas).
    """

    def __init__(self, size: int = IMG_SIZE):
        self.size = size

    def __call__(self, img):
        w, h = img.size
        s = min(w, h)
        left, top = (w - s) // 2, (h - s) // 2
        return img.crop((left, top, left + s, top + s)).resize((self.size, self.size), Image.BILINEAR)


def _fill(mean):
    # Color medio de la normalización (queda en 0 tras normalizar): para las esquinas al rotar
    return tuple(int(round(m * 255)) for m in mean)


def get_train_tf(img_size: int = IMG_SIZE, mean=MEAN, std=STD):
    """Transformaciones de entrenamiento (con data augmentation)."""
    fill = _fill(mean)
    return transforms.Compose([
        CenterSquare(img_size),
        transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20, fill=fill),     # las esquinas se rellenan con el mismo color
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


def get_eval_tf(img_size: int = IMG_SIZE, mean=MEAN, std=STD):
    """Transformaciones de validación/test (sin aleatoriedad)."""
    return transforms.Compose([
        CenterSquare(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


class BorderOnly:
    """Tapa el centro de la imagen (lo deja en 0 = color medio tras normalizar)
    y conserva solo un marco de ancho `frac`. Sirve para medir cuánto aprende
    el modelo del fondo y no de la hoja."""

    def __init__(self, frac: float = 0.12):
        self.frac = frac

    def __call__(self, t):
        _, h, w = t.shape
        mh, mw = int(h * self.frac), int(w * self.frac)
        t = t.clone()
        t[:, mh:h - mh, mw:w - mw] = 0
        return t


def get_border_tf(train: bool, frac: float = 0.12, img_size: int = IMG_SIZE, mean=MEAN, std=STD):
    """Solo el marco de la imagen. En train, únicamente flips (un recorte
    aleatorio movería la hoja hacia el borde)."""
    aug = [transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip()] if train else []
    return transforms.Compose([
        CenterSquare(img_size), *aug,
        transforms.ToTensor(), transforms.Normalize(mean, std), BorderOnly(frac),
    ])


def denormalize(t, mean=MEAN, std=STD):
    """Tensor normalizado (C,H,W) -> imagen numpy (H,W,C) en [0,1] para graficar."""
    return (t.permute(1, 2, 0).cpu().numpy() * std + mean).clip(0, 1)
