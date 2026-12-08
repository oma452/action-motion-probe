"""Version 2 temporal and appearance interventions."""

import torch
import torch.nn.functional as F

CONDITIONS = ("original", "shuffled", "reversed", "repeated", "blurred", "downsample_2",
              "downsample_4", "patch_scrambled", "frame_difference", "first_half")
CONDITION_DOCS = {
    "original": "Keeps RGB appearance and temporal order unchanged.",
    "shuffled": "Keeps individual frames but destroys their temporal order.",
    "reversed": "Keeps the frames but reverses direction and event order.",
    "repeated": "Keeps a center-frame appearance and removes temporal change.",
    "blurred": "Keeps broad layout and order while suppressing fine appearance detail.",
    "downsample_2": "Keeps a coarser motion path and discards intermediate samples.",
    "downsample_4": "Keeps a still coarser motion path and discards more samples.",
    "patch_scrambled": "Keeps patch trajectories under one shared permutation but destroys global scene layout.",
    "frame_difference": "Keeps mostly frame-to-frame intensity change and suppresses static RGB appearance.",
    "first_half": "Keeps early frames and hides later outcomes by resampling to the clip length.",
}


def perturb_clip(clip: torch.Tensor, condition: str, seed: int = 0, patch_grid: int = 4) -> torch.Tensor:
    """Intervene on TCHW frames; each condition documents the signal it preserves."""
    if clip.ndim != 4 or not clip.shape[0]:
        raise ValueError("clip must have shape (T,C,H,W) with at least one frame")
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown v2 condition: {condition}")
    t, c, h, w = clip.shape
    if condition == "original":
        return clip.clone()
    if condition == "shuffled":
        # Keeps individual-frame appearance; destroys the clip's temporal order.
        return clip[torch.randperm(t, generator=torch.Generator().manual_seed(seed))]
    if condition == "reversed":
        # Keeps frames and temporal spacing; reverses direction and event order.
        return clip.flip(0)
    if condition == "repeated":
        # Keeps one representative appearance; removes all temporal change.
        return clip[t // 2].unsqueeze(0).expand_as(clip).clone()
    if condition == "blurred":
        # Keeps broad spatial layout and frame order; suppresses fine appearance detail.
        return F.avg_pool2d(clip.float(), kernel_size=5, stride=1, padding=2).round().clamp(0, 255).to(clip.dtype)
    if condition in ("downsample_2", "downsample_4"):
        # Keeps a coarser motion trajectory; discards intermediate temporal samples.
        stride = int(condition.rsplit("_", 1)[1])
        sparse = clip[::stride]
        return torch.cat((sparse, sparse[-1:].expand(t - len(sparse), -1, -1, -1)), 0)
    if condition == "first_half":
        # Keeps only the early action; hides later event outcomes, then restores length.
        early = clip[:max(1, (t + 1) // 2)]
        indices = torch.linspace(0, len(early) - 1, t).round().long()
        return early[indices]
    if condition == "patch_scrambled":
        # Keeps local patch motion with a shared permutation; destroys global layout/scene.
        padded_h = ((h + patch_grid - 1) // patch_grid) * patch_grid
        padded_w = ((w + patch_grid - 1) // patch_grid) * patch_grid
        padded = F.pad(clip, (0, padded_w - w, 0, padded_h - h))
        ph, pw = padded_h // patch_grid, padded_w // patch_grid
        patches = padded.reshape(t, c, patch_grid, ph, patch_grid, pw).permute(0, 2, 4, 1, 3, 5)
        order = torch.randperm(patch_grid * patch_grid,
                               generator=torch.Generator().manual_seed(seed))
        patches = patches.reshape(t, patch_grid * patch_grid, c, ph, pw)[:, order]
        scrambled = patches.reshape(t, patch_grid, patch_grid, c, ph, pw).permute(0, 3, 1, 4, 2, 5).reshape(t, c, padded_h, padded_w)
        return scrambled[:, :, :h, :w]
    # Keeps frame-to-frame intensity change; destroys most static RGB appearance.
    values = clip.float() / 255.0
    diff = torch.zeros_like(values)
    diff[1:] = (values[1:] - values[:-1]).abs()
    scale = diff.amax(dim=(1, 2, 3), keepdim=True).clamp_min(1e-6)
    return (diff / scale * 255).round().to(clip.dtype)
