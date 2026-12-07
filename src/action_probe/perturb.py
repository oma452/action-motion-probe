import torch
import torch.nn.functional as F


CONDITIONS = ("original", "shuffled", "repeated", "reversed", "blurred")


def perturb_clip(
    clip: torch.Tensor,
    condition: str,
    seed: int,
) -> torch.Tensor:
    """Apply a frame-level intervention to a TCHW video tensor."""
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

    # A small spatial mean filter reduces appearance detail without changing order.
    frames = clip.float()
    blurred = F.avg_pool2d(frames, kernel_size=5, stride=1, padding=2)
    return blurred.round().clamp(0, 255).to(clip.dtype)
