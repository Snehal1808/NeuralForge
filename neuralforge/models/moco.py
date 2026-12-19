
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from .backbones import build_backbone
from .heads import ProjectionHead

class MoCo(nn.Module):
    def __init__(self, backbone="resnet18", projection_dim=128, queue_size=4096,
                 momentum=0.999, image_size=32):
        super().__init__()
        self.query_encoder, dim = build_backbone(backbone, image_size)
        self.query_projector = ProjectionHead(dim, 512, projection_dim)
        self.key_encoder = copy.deepcopy(self.query_encoder)
        self.key_projector = copy.deepcopy(self.query_projector)
        self.momentum = momentum
        for p in list(self.key_encoder.parameters()) + list(self.key_projector.parameters()):
            p.requires_grad = False
        self.register_buffer("queue", F.normalize(torch.randn(projection_dim, queue_size), dim=0))
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def update_key_encoder(self):
        for q, k in zip(self.query_encoder.parameters(), self.key_encoder.parameters()):
            k.data.mul_(self.momentum).add_(q.data, alpha=1-self.momentum)
        for q, k in zip(self.query_projector.parameters(), self.key_projector.parameters()):
            k.data.mul_(self.momentum).add_(q.data, alpha=1-self.momentum)
        for q, k in zip(self.query_encoder.buffers(), self.key_encoder.buffers()):
            k.copy_(q)
        for q, k in zip(self.query_projector.buffers(), self.key_projector.buffers()):
            k.copy_(q)

    @torch.no_grad()
    def encode_key(self, x):
        return F.normalize(self.key_projector(self.key_encoder(x)), dim=1)

    def encode_query(self, x):
        return F.normalize(self.query_projector(self.query_encoder(x)), dim=1)

    @torch.no_grad()
    def enqueue(self, keys):
        keys = keys.detach()
        batch_size = keys.shape[0]
        queue_size = self.queue.shape[1]
        if batch_size > queue_size:
            keys = keys[-queue_size:]
            batch_size = queue_size
        ptr = int(self.queue_ptr.item())
        first = min(batch_size, queue_size - ptr)
        self.queue[:, ptr:ptr+first] = keys[:first].T
        remaining = batch_size - first
        if remaining:
            self.queue[:, :remaining] = keys[first:].T
        self.queue_ptr[0] = (ptr + batch_size) % queue_size
