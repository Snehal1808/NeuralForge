import torch

from neuralforge.models.simclr import SimCLR
from neuralforge.models.byol import BYOL
from neuralforge.models.moco import MoCo


def test_simclr_forward_shapes():
    model = SimCLR(projection_dim=32, hidden_dim=64)
    model.eval()
    with torch.inference_mode():
        features, projection = model(torch.randn(2, 3, 32, 32))
    assert features.shape == (2, 512)
    assert projection.shape == (2, 32)


def test_byol_online_and_target_shapes():
    model = BYOL(
        projection_dim=32,
        hidden_dim=64,
        predictor_hidden_dim=64,
    )
    model.eval()
    with torch.inference_mode():
        features, prediction = model.forward_online(torch.randn(2, 3, 32, 32))
        target = model.forward_target(torch.randn(2, 3, 32, 32))
    assert features.shape == (2, 512)
    assert prediction.shape == (2, 32)
    assert target.shape == (2, 32)
    assert all(not parameter.requires_grad for parameter in model.target_encoder.parameters())


def test_moco_query_key_and_queue_shapes():
    model = MoCo(projection_dim=32, queue_size=64)
    model.eval()
    sample = torch.randn(2, 3, 32, 32)
    with torch.inference_mode():
        query = model.encode_query(sample)
        key = model.encode_key(sample)
    assert query.shape == (2, 32)
    assert key.shape == (2, 32)
    assert model.queue.shape == (32, 64)
