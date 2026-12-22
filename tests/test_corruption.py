import pandas as pd
import torch

from action_probe.analysis import summarize
from action_probe.perturb import CORRUPTION_CONDITIONS, perturb_clip


def sample_clip():
    generator = torch.Generator().manual_seed(0)
    return torch.randint(0, 256, (4, 3, 16, 16), generator=generator).to(torch.uint8)


def test_corruption_conditions_preserve_shape_and_dtype():
    clip = sample_clip()
    for condition in CORRUPTION_CONDITIONS:
        result = perturb_clip(clip, condition, seed=17)
        assert result.shape == clip.shape
        assert result.dtype == clip.dtype


def test_noise_is_reproducible_and_seed_dependent():
    clip = sample_clip()
    first = perturb_clip(clip, "noise_s2", seed=17, noise_seed=123)
    second = perturb_clip(clip, "noise_s2", seed=99, noise_seed=123)
    other = perturb_clip(clip, "noise_s2", seed=17, noise_seed=456)
    assert torch.equal(first, second)
    assert not torch.equal(first, other)
    assert not torch.equal(first, clip)


def test_noise_severity_increases_deviation():
    clip = torch.full((4, 3, 32, 32), 128, dtype=torch.uint8)
    deviations = []
    for condition in ("noise_s1", "noise_s2", "noise_s3"):
        result = perturb_clip(clip, condition, seed=17, noise_seed=7)
        deviations.append((result.float() - 128).abs().mean().item())
    assert deviations[0] < deviations[1] < deviations[2]


def test_blur_severity_reduces_variation_and_s1_matches_v1_interior():
    clip = sample_clip()
    # Same 5x5 kernel as the v1 "blurred" condition; only border padding
    # differs (replicate here, zero in v1), so interiors agree exactly.
    assert torch.equal(
        perturb_clip(clip, "blur_s1", seed=1)[:, :, 2:-2, 2:-2],
        perturb_clip(clip, "blurred", seed=1)[:, :, 2:-2, 2:-2],
    )
    stds = [
        perturb_clip(clip, condition, seed=1).float().std().item()
        for condition in ("blur_s1", "blur_s2", "blur_s3")
    ]
    assert stds[0] > stds[1] > stds[2]


def test_photometric_brightens_and_flattens():
    clip = sample_clip()
    result = perturb_clip(clip, "photometric_s3", seed=1)
    assert result.float().mean() > clip.float().mean()
    assert result.float().std() < clip.float().std()


def test_summary_without_shuffled_condition():
    rows = []
    for seed in (17, 29, 43):
        for condition, correct in (("original", 1), ("noise_s3", 0)):
            rows.append(
                {
                    "model": "mvit_v2_s",
                    "seed": seed,
                    "condition": condition,
                    "true_class": "Archery",
                    "correct": correct,
                }
            )
    _, _, summary = summarize(pd.DataFrame(rows))
    noise = summary[summary["condition"] == "noise_s3"].iloc[0]
    assert noise["mean_accuracy"] == 0.0
    assert noise["accuracy_drop_vs_original"] == 1.0
    assert pd.isna(noise["motion_reliance"])
