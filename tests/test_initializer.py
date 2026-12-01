
import torch


from golewm.savi.initializer import Learned


def test_learned_normalize_initial_slots():
    init = Learned(num_slots=3, slot_dim=16, normalize=True)
    with torch.no_grad():
        init.initial_slots.mul_(10).add_(3)
    s = init(4)
    assert s.shape == (4, 3, 16)
    assert s.mean(-1).abs().max() < 1e-5 and (s.std(-1, unbiased=False) - 1).abs().max() < 1e-3
    assert not any(p is not init.initial_slots for p in init.parameters())  # no affine parameters


def test_learned_default_is_unnormalized():
    plain = Learned(num_slots=3, slot_dim=16)
    assert torch.equal(plain(2)[0], plain.initial_slots[0])
