
import torch.nn as nn
from .backbones import build_backbone
from .heads import ProjectionHead

class SimCLR(nn.Module):
    def __init__(self, backbone="resnet18", projection_dim=128, hidden_dim=512, image_size=32):
        super().__init__()
        self.encoder, dim = build_backbone(backbone, image_size)
        self.projector = ProjectionHead(dim, hidden_dim, projection_dim)
    def forward(self, x):
        h = self.encoder(x)
        z = self.projector(h)
        return h, z
