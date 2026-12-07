import copy
import numpy as np
import pytest
import torch
from torch.nn import functional as F

from nrsanet import NRSANet, ModelConfig
from nrsanet.losses import HybridLoss
from nrsanet.modules import LinearSSM, GlobalAttention, NBDM, local_variance
from nrsanet.scattering import ScatteringPrior

torch.set_num_threads(2)


def test_fft_state_matches_direct_recurrence_and_gradients():
    torch.manual_seed(7)
    fast = LinearSSM(4, 3).double(); reference = copy.deepcopy(fast)
    x = torch.randn(2, 9, 4, dtype=torch.float64, requires_grad=True)
    y = x.detach().clone().requires_grad_()
    value = reference.input(y); a = .99*reference.transition.sigmoid()
    state = torch.zeros(2, 3, dtype=torch.float64); states = []
    for t in range(9):
        state = state*a+value[:, t]; states.append(state)
    expected = reference.output(torch.stack(states, dim=1)); actual = fast(x)
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
    actual.square().sum().backward(); expected.square().sum().backward()
    torch.testing.assert_close(x.grad, y.grad, rtol=1e-9, atol=1e-9)
    for (name, parameter), (_, other) in zip(fast.named_parameters(), reference.named_parameters()):
        torch.testing.assert_close(parameter.grad, other.grad, rtol=1e-9, atol=1e-9, msg=name)


def test_chunked_global_attention_matches_full_attention():
    module = GlobalAttention(8, heads=2, chunk=3, checkpoint_attention=False).double()
    x = torch.randn(2, 8, 3, 4, dtype=torch.float64)
    tokens = x.flatten(2).transpose(1, 2)
    q,k,v = module.qkv(tokens).reshape(2, 12, 3, 2, 4).permute(2, 0, 3, 1, 4)
    expected = module.output((((q@k.transpose(-1, -2))/2).softmax(-1)@v).transpose(1, 2).reshape(2, 12, 8))
    torch.testing.assert_close(module(x), expected.transpose(1, 2).reshape_as(x))


def test_noise_variance_and_difference_preserve_constant_field():
    module = NBDM(8)
    x = torch.ones(2, 8, 5, 7)
    difference, noise = module.difference(x)
    torch.testing.assert_close(noise, torch.zeros_like(noise), atol=1e-6, rtol=0)
    torch.testing.assert_close(difference, torch.zeros_like(x))
    changed = x.clone(); changed[:, :, 2, 3] = 3
    assert local_variance(changed).max() > 0


@pytest.mark.parametrize("shape", [(32,32),(35,49)])
def test_complete_model_deep_loss_and_all_gradients(shape):
    torch.manual_seed(7)
    cfg = ModelConfig(num_classes=3,backbone="demo",channels=16,heads=2,state_dim=8,checkpoint_attention=True)
    model = NRSANet(cfg)
    x = torch.rand(1,3,*shape)
    prior = torch.zeros(1,4,*shape); prior[:,1:] = 1/3
    output = model(x,prior)
    assert len(output["stages"]) == 5 and output["logits"].shape == (1,3,*shape)
    target = torch.randint(0,3,(1,*shape)); target[:,:2]=255
    result = HybridLoss([1,2,1])(output,target); result["total"].backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None,name
        assert torch.isfinite(parameter.grad).all(),name


def test_all_ignored_loss_has_finite_zero_gradient():
    logits = torch.randn(1,3,8,8,requires_grad=True)
    result = HybridLoss([1,1,1])({"stages":[logits]*5},torch.full((1,8,8),255))
    assert result["total"].item() == 0
    result["total"].backward(); assert torch.isfinite(logits.grad).all()
