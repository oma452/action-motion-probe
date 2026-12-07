from dataclasses import dataclass
from pathlib import Path
import random

import torch
from torchvision.io import read_video


@dataclass(frozen=True)
class Clip:
    path: Path
    class_name: str


def build_test_clips(
    video_root: str | Path,
    test_list: str | Path,
    class_names: list[str],
    clips_per_class: int,
    selection_seed: int,
) -> list[Clip]:
    """Read the official UCF101 split list and choose a reproducible class subset."""
    video_root, test_list = Path(video_root), Path(test_list)
    if not video_root.is_dir():
        raise FileNotFoundError(
            f"UCF101 video directory not found: {video_root}. "
            "Download and extract the official UCF101 videos first."
        )
    if not test_list.is_file():
        raise FileNotFoundError(
            f"UCF101 split list not found: {test_list}. "
            "Run `python download_ucf101.py` to fetch the official split files."
        )
    if clips_per_class < 1:
        raise ValueError("clips_per_class must be positive")

    wanted = set(class_names)
    grouped: dict[str, list[Path]] = {name: [] for name in class_names}
    for line in test_list.read_text(encoding="utf-8").splitlines():
        relative = line.strip().split()[0] if line.strip() else ""
        if not relative:
            continue
        parts = Path(relative).parts
        if len(parts) < 2:
            raise ValueError(f"Invalid UCF101 test-list entry: {relative}")
        class_name = parts[-2]
        if class_name in wanted:
            grouped[class_name].append(video_root.joinpath(*parts))

    rng = random.Random(selection_seed)
    selected: list[Clip] = []
    for class_name in class_names:
        candidates = sorted(set(grouped[class_name]))
        if not candidates:
            raise ValueError(
                f"No test videos found for {class_name!r}; check the official "
                "split list and configured UCF101 class names."
            )
        missing = [path for path in candidates if not path.is_file()]
        if missing:
            sample = ", ".join(str(path) for path in missing[:3])
            raise FileNotFoundError(
                f"{len(missing)} listed test videos are missing for {class_name}; "
                f"examples: {sample}"
            )
        rng.shuffle(candidates)
        selected.extend(
            Clip(path, class_name) for path in candidates[:clips_per_class]
        )
    return selected


def read_clip(path: str | Path, frames_per_clip: int) -> torch.Tensor:
    """Decode and evenly sample a clip as uint8 TCHW, repeating short clips."""
    video, _, _ = read_video(str(path), pts_unit="sec", output_format="TCHW")
    if video.numel() == 0:
        raise ValueError(f"No video frames could be decoded from {path}")
    indices = torch.linspace(0, video.shape[0] - 1, frames_per_clip).round().long()
    return video[indices].contiguous()
