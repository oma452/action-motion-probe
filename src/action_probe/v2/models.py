"""V2 model loaders and strict label-map validation."""

import torch
from torchvision.models.video import MViT_V2_S_Weights, R2Plus1D_18_Weights, mvit_v2_s, r2plus1d_18


def load_kinetics(name: str, device: torch.device):
    if name == "r2plus1d_18":
        weights, ctor = R2Plus1D_18_Weights.DEFAULT, r2plus1d_18
    elif name == "mvit_v2_s":
        weights, ctor = MViT_V2_S_Weights.DEFAULT, mvit_v2_s
    elif name == "videomae_kinetics":
        from transformers import VideoMAEForVideoClassification, VideoMAEImageProcessor
        model_id = "MCG-NJU/videomae-base-finetuned-kinetics"
        model = VideoMAEForVideoClassification.from_pretrained(model_id).eval().to(device)
        processor = VideoMAEImageProcessor.from_pretrained(model_id)
        labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
        return model, processor, labels, "hf"
    else:
        raise ValueError(f"Unknown Kinetics model: {name}")
    model = ctor(weights=weights).eval().to(device)
    return model, weights.transforms(), list(weights.meta["categories"]), "torchvision"


def resolve_exact(categories: list[str], labels_by_class: dict[str, list[str]]) -> dict[str, list[int]]:
    """Resolve exact case-sensitive labels; fail loudly on every mismatch."""
    indices = {label: i for i, label in enumerate(categories)}
    missing = [(cls, label) for cls, labels in labels_by_class.items() for label in labels if label not in indices]
    if missing:
        raise ValueError("Exact model-label mismatch: " + "; ".join(f"{c} -> {label!r}" for c, label in missing))
    return {cls: [indices[label] for label in labels] for cls, labels in labels_by_class.items()}


def load_ssv2(model_id: str, device: torch.device):
    from transformers import VideoMAEForVideoClassification, VideoMAEImageProcessor
    model = VideoMAEForVideoClassification.from_pretrained(model_id).eval().to(device)
    processor = VideoMAEImageProcessor.from_pretrained(model_id)
    labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
    return model, processor, labels
