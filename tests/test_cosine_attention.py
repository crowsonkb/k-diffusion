import torch

from k_diffusion.models.image_transformer_v2 import scale_for_cosine_sim, scale_for_cosine_sim_qkv


def test_cosine_scale_at_and_below_zero():
    scale = torch.tensor([-4., 0., 4.], requires_grad=True)
    qkv = torch.ones(1, 2, 3, 3, 4, requires_grad=True)
    q, k, v = scale_for_cosine_sim_qkv(qkv, scale, 1e-6).unbind(2)
    torch.testing.assert_close(q[:, :, 0], q[:, :, 2])
    torch.testing.assert_close(v, qkv[:, :, 2])
    (q * k).sum().backward()
    assert torch.isfinite(scale.grad).all()
    assert torch.isfinite(qkv.grad).all()


def test_positive_cosine_scale():
    q = torch.tensor([[3., 4.]])
    k = torch.tensor([[0., 2.]])
    scaled_q, scaled_k = scale_for_cosine_sim(q, k, torch.tensor(9.), 1e-6)
    torch.testing.assert_close(scaled_q, 3 * q / (q.square().sum() + 1e-6).sqrt())
    torch.testing.assert_close(scaled_k, 3 * k / (k.square().sum() + 1e-6).sqrt())
