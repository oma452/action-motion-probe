import torch

from action_probe.perturb import perturb_clip


def sample_clip():
    return torch.arange(4, dtype=torch.uint8).view(4, 1, 1, 1).expand(4, 3, 5, 5)


def test_shuffle_is_reproducible_and_preserves_frames():
    clip = sample_clip()
    first = perturb_clip(clip, "shuffled", seed=5)
    second = perturb_clip(clip, "shuffled", seed=5)
    assert torch.equal(first, second)
    assert sorted(first[:, 0, 0, 0].tolist()) == [0, 1, 2, 3]


def test_repeated_uses_one_frame_for_all_sixteen_positions():
    clip = sample_clip().repeat(4, 1, 1, 1)
    result = perturb_clip(clip, "repeated", seed=1)
    assert result.shape == clip.shape
    assert torch.equal(result[0], result[-1])


def test_reverse_and_blur_preserve_video_shape():
    clip = sample_clip()
    assert torch.equal(perturb_clip(clip, "reversed", 1), clip.flip(0))
    assert perturb_clip(clip, "blurred", 1).shape == clip.shape
