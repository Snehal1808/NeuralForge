
import torch.nn as nn
from torchvision.models import resnet18, resnet50

def build_backbone(name="resnet18", image_size=32):
    if name == "resnet18":
        model = resnet18(weights=None)
    elif name == "resnet50":
        model = resnet50(weights=None)
    else:
        raise ValueError("backbone must be resnet18 or resnet50")
    # CIFAR-sized images benefit from preserving early spatial resolution.
    if image_size <= 64:
        model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()
    feature_dim = model.fc.in_features
    model.fc = nn.Identity()
    return model, feature_dim
