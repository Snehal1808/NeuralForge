
import torch
from neuralforge.models.moco import MoCo

def test_queue_pointer_and_shape():
    model=MoCo(projection_dim=16,queue_size=32)
    model.enqueue(torch.randn(8,16))
    assert model.queue.shape==(16,32)
    assert int(model.queue_ptr.item())==8
