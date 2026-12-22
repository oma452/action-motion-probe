import torch
import torch.nn.functional as F


CONDITIONS = (
    "original",
    "shuffled",
    "repeated",
    "reversed",
    "blurred",
    "noise_s1",
    "noise_s2",
    "noise_s3",
    "blur_s1",
    "blur_s2",
    "blur_s3",
    "photometric_s1",
    "photometric_s2",
    "photometric_s3",
)

# Corruption severities, applied per frame on the uint8 (0-255) scale.
# Gaussian noise standard deviations.
NOISE_SIGMA = {"noise_s1": 10.0, "noise_s2": 25.0, "noise_s3": 50.0}
# Spatial mean-filter kernel sizes (blur_s1 matches the v1 "blurred" condition).
BLUR_KERNEL = {"blur_s1": 5, "blur_s2": 9, "blur_s3": 15}
# (contrast factor around the per-frame mean, brightness offset) pairs:
# contrast is reduced while brightness is raised.
PHOTOMETRIC = {
    "photometric_s1": (0.85, 10.0),
    "photometric_s2": (0.70, 20.0),
    "photometric_s3": (0.50, 30.0),
}

CORRUPTION_CONDITIONS = tuple(NOISE_SIGMA) + tuple(BLUR_KERNEL) + tuple(PHOTOMETRIC)


def _to_uint8(frames: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return frames.round().clamp(0, 255).to(dtype)


def perturb_clip(
    clip: torch.Tensor,
    condition: str,
    seed: int,
    noise_seed: int | None = None,
) -> torch.Tensor:
    """Apply a frame-level intervention to a TCHW video tensor.

    ``noise_seed`` optionally overrides ``seed`` for the Gaussian-noise
    conditions so each clip can receive an independent noise draw while the
    shuffle permutation keeps using the plain experiment seed.
    """
    if clip.ndim != 4 or clip.shape[0] < 1:
        raise ValueError("clip must have shape (T, C, H, W) with at least one frame")
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown perturbation condition: {condition}")
    if condition == "original":
        return clip
    if condition == "shuffled":
        generator = torch.Generator(device="cpu").manual_seed(seed)
        order = torch.randperm(clip.shape[0], generator=generator)
        return clip[order]
    if condition == "repeated":
        return clip[clip.shape[0] // 2].unsqueeze(0).expand_as(clip).clone()
    if condition == "reversed":
        return clip.flip(0)
    if condition in NOISE_SIGMA:
        generator = torch.Generator(device="cpu").manual_seed(
            seed if noise_seed is None else noise_seed
        )
        noise = torch.randn(clip.shape, generator=generator) * NOISE_SIGMA[condition]
        return _to_uint8(clip.float() + noise, clip.dtype)
    if condition in PHOTOMETRIC:
        contrast, brightness = PHOTOMETRIC[condition]
        frames = clip.float()
        mean = frames.mean(dim=(1, 2, 3), keepdim=True)
        return _to_uint8((frames - mean) * contrast + mean + brightness, clip.dtype)

    # "blurred" (v1) and blur_s1/s2/s3: a spatial mean filter reduces
    # appearance detail without changing frame order. The v1 condition keeps
    # its original zero padding so published numbers stay reproducible; the
    # corruption arm uses replicate padding, since zero padding darkens the
    # borders more at larger kernels and would confound severity with an
    # edge artifact.
    if condition == "blurred":
        blurred = F.avg_pool2d(clip.float(), kernel_size=5, stride=1, padding=2)
        return _to_uint8(blurred, clip.dtype)
    kernel = BLUR_KERNEL[condition]
    padded = F.pad(clip.float(), (kernel // 2,) * 4, mode="replicate")
    blurred = F.avg_pool2d(padded, kernel_size=kernel, stride=1)
    return _to_uint8(blurred, clip.dtype)
