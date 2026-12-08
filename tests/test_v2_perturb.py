import torch

from action_probe.v2.perturb import CONDITIONS, perturb_clip


def clip():
    return torch.arange(16, dtype=torch.uint8).view(16, 1, 1, 1).expand(16, 3, 16, 16).clone()


def test_every_condition_preserves_shape_and_is_deterministic():
    x = clip()
    for condition in CONDITIONS:
        assert torch.equal(perturb_clip(x, condition, 13, 4), perturb_clip(x, condition, 13, 4))
        assert perturb_clip(x, condition, 13, 4).shape == x.shape


def test_patch_scramble_uses_same_permutation_across_frames():
    x = torch.zeros((16, 3, 16, 16), dtype=torch.uint8)
    for row in range(4):
        for col in range(4):
            x[:, :, row * 4:(row + 1) * 4, col * 4:(col + 1) * 4] = row * 4 + col
    x[1:] = x[1:] + 1
    y = perturb_clip(x, "patch_scrambled", 8, 4)
    assert torch.equal(y[1] - y[0], torch.ones_like(y[0]))


def test_temporal_conditions_have_expected_order():
    x = clip()
    assert torch.equal(perturb_clip(x, "reversed")[0], x[-1])
    assert torch.equal(perturb_clip(x, "downsample_2")[:8], x[0::2])
    assert torch.equal(perturb_clip(x, "first_half")[-1], x[7])
