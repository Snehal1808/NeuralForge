
import torch
from neuralforge.models.simclr import SimCLR
from neuralforge.models.byol import BYOL
from neuralforge.models.moco import MoCo

def build_method(cfg):
    method = cfg["method"].lower()
    common = dict(backbone=cfg.get("backbone","resnet18"), image_size=cfg.get("image_size",32))
    if method == "simclr":
        return SimCLR(**common, projection_dim=cfg.get("projection_dim",128),
                      hidden_dim=cfg.get("projection_hidden_dim",512))
    if method == "byol":
        return BYOL(**common, projection_dim=cfg.get("projection_dim",256),
                    hidden_dim=cfg.get("projection_hidden_dim",512),
                    predictor_hidden_dim=cfg.get("predictor_hidden_dim",512),
                    base_momentum=cfg.get("base_momentum",0.996))
    if method == "moco":
        return MoCo(**common, projection_dim=cfg.get("projection_dim",128),
                    queue_size=cfg.get("queue_size",4096), momentum=cfg.get("momentum",0.999))
    raise ValueError(f"Unknown method {method}")

def build_optimizer(model, cfg):
    method = cfg.get("optimizer","adamw").lower()
    params = [p for p in model.parameters() if p.requires_grad]
    if method == "sgd":
        return torch.optim.SGD(params, lr=cfg.get("learning_rate",0.03),
                               momentum=0.9, weight_decay=cfg.get("weight_decay",1e-4))
    return torch.optim.AdamW(params, lr=cfg.get("learning_rate",3e-4),
                              weight_decay=cfg.get("weight_decay",1e-4))
