import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet50_Weights


def build_resnet50(num_classes: int = 1, freeze_backbone: bool = True, dropout: float = 0.3) -> nn.Module:
    weights = ResNet50_Weights.DEFAULT
    model = models.resnet50(weights=weights)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
    return model


def set_gradual_unfreeze(model: nn.Module, unfreeze_layer4: bool = True, unfreeze_layer3: bool = False) -> None:
    if unfreeze_layer4:
        for param in model.layer4.parameters():
            param.requires_grad = True
    if unfreeze_layer3:
        for param in model.layer3.parameters():
            param.requires_grad = True
    for param in model.fc.parameters():
        param.requires_grad = True
