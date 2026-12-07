import torch
from torchvision.models.video import (
    MViT_V2_S_Weights,
    R2Plus1D_18_Weights,
    mvit_v2_s,
    r2plus1d_18,
)


MODEL_SPECS = {
    "r2plus1d_18": (r2plus1d_18, R2Plus1D_18_Weights.DEFAULT),
    "mvit_v2_s": (mvit_v2_s, MViT_V2_S_Weights.DEFAULT),
}


def create_model(name: str, device: torch.device):
    """Load an unmodified Kinetics-pretrained torchvision video classifier."""
    if name not in MODEL_SPECS:
        raise ValueError(
            f"Unsupported model {name!r}; choose from {', '.join(MODEL_SPECS)}"
        )
    constructor, weights = MODEL_SPECS[name]
    model = constructor(weights=weights).eval().to(device)
    return model, weights.transforms(), list(weights.meta["categories"])


def resolve_labels(categories: list[str], target_labels: dict[str, str]) -> dict[str, int]:
    """Map configured Kinetics category labels to pretrained output indices."""
    indices = {label.casefold(): index for index, label in enumerate(categories)}
    resolved: dict[str, int] = {}
    missing: list[str] = []
    for class_name, label in target_labels.items():
        index = indices.get(label.casefold())
        if index is None:
            missing.append(f"{class_name} -> {label}")
        else:
            resolved[class_name] = index
    if missing:
        raise ValueError(
            "Configured labels are absent from this model's pretrained categories: "
            + ", ".join(missing)
        )
    return resolved
