
import torch


from golewm.savi.slot_metrics import compute_slot_stats


def test_single_real_slot_group_still_omits_degenerate_metrics():
    b, t, h, w = 2, 3, 8, 8
    masks = torch.rand(b, t, 1, 1, h, w)
    slots = torch.randn(b, t, 1, 16)
    stats = compute_slot_stats(slots, masks)
    assert "slot_mask_peak" not in stats
    assert "slot_norm" in stats
