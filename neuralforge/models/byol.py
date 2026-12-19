
import copy
import torch
import torch.nn as nn
from .backbones import build_backbone
from .heads import ProjectionHead, Predictor

class BYOL(nn.Module):
    def __init__(self, backbone="resnet18", projection_dim=256, hidden_dim=512,
                 predictor_hidden_dim=512, image_size=32, base_momentum=0.996):
        super().__init__()
        self.online_encoder, dim = build_backbone(backbone, image_size)
        self.online_projector = ProjectionHead(dim, hidden_dim, projection_dim)
        self.predictor = Predictor(projection_dim, predictor_hidden_dim)
        self.target_encoder = copy.deepcopy(self.online_encoder)
        self.target_projector = copy.deepcopy(self.online_projector)
        self.base_momentum = base_momentum
        self._freeze_target()

    def _freeze_target(self):
        for p in list(self.target_encoder.parameters()) + list(self.target_projector.parameters()):
            p.requires_grad = False

    def update_target(self, momentum=None):
        m = self.base_momentum if momentum is None else momentum
        with torch.no_grad():
            for online, target in zip(self.online_encoder.parameters(), self.target_encoder.parameters()):
                target.data.mul_(m).add_(online.data, alpha=1-m)
            for online, target in zip(self.online_projector.parameters(), self.target_projector.parameters()):
                target.data.mul_(m).add_(online.data, alpha=1-m)
            # Keep target BN buffers synchronized for stable running statistics.
            for online, target in zip(self.online_encoder.buffers(), self.target_encoder.buffers()):
                if online.dtype.is_floating_point:
                    target.copy_(online)
                else:
                    target.copy_(online)
            for online, target in zip(self.online_projector.buffers(), self.target_projector.buffers()):
                target.copy_(online)

    def forward_online(self, x):
        h = self.online_encoder(x)
        z = self.online_projector(h)
        return h, self.predictor(z)

    @torch.no_grad()
    def forward_target(self, x):
        h = self.target_encoder(x)
        z = self.target_projector(h)
        return z

    def encoder(self):
        return self.online_encoder
