from types import SimpleNamespace

import pytest
import torch



def _scene(b=4, t=2, h=6, w=6, d=8, seed=0):
    """Background pixels share one appearance, a 2x2 'agent' another, at a random position per frame."""
    g = torch.Generator().manual_seed(seed)
    bg, agent = torch.randn(d, generator=g), torch.randn(d, generator=g)
    feats = bg.expand(b, t, h, w, d).clone()
    is_agent = torch.zeros(b, t, h, w, dtype=torch.bool)
    for i in range(b):
        for j in range(t):
            y, x = torch.randint(0, h - 1, (2,), generator=g).tolist()
            is_agent[i, j, y : y + 2, x : x + 2] = True
    feats[is_agent] = agent
    return feats.reshape(b, t, h * w, d), is_agent


def _masks(owner_is_slot1):
    """Hard 2-slot masks (B, T, 2, 1, H, W) from a bool map of which pixels slot 1 owns."""
    m1 = owner_is_slot1.float()
    return torch.stack([1 - m1, m1], dim=2).unsqueeze(3)


def test_train_contrastive_dispatch():
    from golewm.module import MLP
    from train import _contrastive

    feats, is_agent = _scene()
    model = SimpleNamespace(contrastive_proj=MLP(input_dim=8, hidden_dim=8, output_dim=4, norm_fn=None))
    host = SimpleNamespace(model=model)
    masks = _masks(is_agent)
    valid = torch.ones(6, 6, dtype=torch.bool)
    loss_idx, diag_idx = _contrastive(host, feats, masks, valid, 0.1, 0.01)
    assert torch.isfinite(loss_idx) and "contrast_margin" in diag_idx


def test_linear_head_equals_linear_map_of_pooled_content():
    """Mean pooling commutes with a linear layer, so pre-pooling linear == post-pooling linear."""
    from golewm.module import MLP
    from golewm.model import pool_attention_content

    feats, is_agent = _scene()
    masks = _masks(is_agent)
    lin = MLP(8, 8, 4, norm_fn=None).net[0]
    pre_pool = pool_attention_content(lin(feats), masks)
    post_pool = lin(pool_attention_content(feats, masks))
    torch.testing.assert_close(pre_pool, post_pool, atol=1e-5, rtol=1e-5)


def test_train_contrastive_learned_head():
    from golewm.module import MLP
    from train import _contrastive

    feats, is_agent = _scene()
    masks = _masks(is_agent)
    valid = torch.ones(6, 6, dtype=torch.bool)
    proj = MLP(input_dim=8, hidden_dim=8, output_dim=4, norm_fn=None)
    host = SimpleNamespace(model=SimpleNamespace(contrastive_proj=proj))
    loss, _ = _contrastive(host, feats, masks, valid, 0.1, 0.01)
    loss.backward()
    assert torch.isfinite(loss)
    assert proj.net[0].weight.grad is not None
    assert proj.net[-1].weight.grad is not None
