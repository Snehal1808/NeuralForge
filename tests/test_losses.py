
import torch
from neuralforge.losses.contrastive import nt_xent, byol_loss, info_nce

def test_nt_xent_finite():
    z1=torch.randn(8,32); z2=torch.randn(8,32)
    assert torch.isfinite(nt_xent(z1,z2))

def test_byol_loss_finite():
    assert torch.isfinite(byol_loss(torch.randn(8,32),torch.randn(8,32)))

def test_info_nce_finite():
    q=torch.randn(8,32); k=torch.randn(8,32); queue=torch.randn(32,64)
    assert torch.isfinite(info_nce(q,k,queue))
