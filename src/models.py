"""Los 5 modelos del trabajo, con transfer learning (pesos de ImageNet vía timm)."""
import timm
import torch.nn as nn

# Nombre corto -> nombre en timm
MODELS = {
    # CNN
    "resnet50": "resnet50",
    "efficientnet_b0": "efficientnet_b0",
    "densenet121": "densenet121",
    # Transformers
    "vit_b16": "vit_base_patch16_224",
    "swin_t": "swin_tiny_patch4_window7_224",
}


def build_model(name: str, num_classes: int = 8, pretrained: bool = True,
                freeze_backbone: bool = False) -> nn.Module:
    """Crea el modelo y reemplaza la última capa por una de `num_classes` salidas.

    freeze_backbone=True entrena solo la cabeza (feature extraction);
    False hace fine-tuning de toda la red.
    """
    model = timm.create_model(MODELS[name], pretrained=pretrained, num_classes=num_classes)
    if freeze_backbone:
        for p in model.parameters():
            p.requires_grad = False
        for p in model.get_classifier().parameters():
            p.requires_grad = True
    return model


def get_norm(name: str):
    """(mean, std) con los que se preentrenó el modelo. ImageNet para las CNN y
    Swin-T; (0.5, 0.5, 0.5) para ViT-B/16. Hay que normalizar igual que en el
    preentrenamiento para aprovechar bien los pesos."""
    cfg = timm.create_model(MODELS[name], pretrained=False).pretrained_cfg
    return list(cfg["mean"]), list(cfg["std"])


def count_params(model: nn.Module):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
