import logging
from pathlib import Path
import zlib

import pandas as pd
import torch

from .data import Clip, read_clip
from .models import create_model, resolve_labels
from .perturb import perturb_clip

LOGGER = logging.getLogger(__name__)


def _device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but no CUDA device is available")
    return device


def evaluate(
    clips: list[Clip],
    models: list[str],
    target_labels: dict[str, str],
    seeds: list[int],
    conditions: list[str],
    frames_per_clip: int,
    device_name: str = "auto",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run every configured model, seed, clip, and perturbation condition."""
    device = _device(device_name)
    rows: list[dict] = []
    failures: list[dict] = []

    for model_name in models:
        LOGGER.info("Loading pretrained %s on %s", model_name, device)
        model, transform, categories = create_model(model_name, device)
        label_indices = resolve_labels(categories, target_labels)
        class_order = list(target_labels)
        selected_indices = torch.tensor(
            [label_indices[name] for name in class_order], device=device
        )

        for clip_number, clip_info in enumerate(clips, start=1):
            try:
                clip = read_clip(clip_info.path, frames_per_clip)
            except Exception as error:
                LOGGER.error("Could not decode %s: %s", clip_info.path, error)
                failures.append(
                    {
                        "model": model_name,
                        "clip": str(clip_info.path),
                        "error": str(error),
                    }
                )
                continue

            if clip_number % 25 == 0:
                LOGGER.info("%s: processed %d/%d clips", model_name, clip_number, len(clips))
            # Independent, reproducible noise draw per clip and seed; the
            # shuffle permutation keeps using the plain experiment seed so
            # v1 results stay reproducible.
            clip_key = zlib.crc32(str(clip_info.path).encode("utf-8"))
            for seed in seeds:
                for condition in conditions:
                    changed = perturb_clip(
                        clip,
                        condition,
                        seed,
                        noise_seed=clip_key + seed * 1_000_003,
                    )
                    try:
                        transformed = transform(changed).to(device)
                        # The torchvision video weight transform returns C,T,H,W.
                        inputs = transformed.unsqueeze(0)
                        with torch.inference_mode():
                            logits = model(inputs)[0].index_select(0, selected_indices)
                            probabilities = logits.softmax(dim=0)
                            predicted_index = int(probabilities.argmax().item())
                        predicted_class = class_order[predicted_index]
                        rows.append(
                            {
                                "model": model_name,
                                "seed": seed,
                                "condition": condition,
                                "clip": str(clip_info.path),
                                "true_class": clip_info.class_name,
                                "predicted_class": predicted_class,
                                "correct": int(predicted_class == clip_info.class_name),
                                "confidence": float(probabilities[predicted_index].item()),
                            }
                        )
                    except Exception as error:
                        LOGGER.error(
                            "Inference failed for %s / %s / seed %s: %s",
                            clip_info.path,
                            condition,
                            seed,
                            error,
                        )
                        failures.append(
                            {
                                "model": model_name,
                                "clip": str(clip_info.path),
                                "condition": condition,
                                "seed": seed,
                                "error": str(error),
                            }
                        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if not rows:
        raise RuntimeError("No experiment predictions were produced; see logged failures")
    return pd.DataFrame(rows), pd.DataFrame(failures)


def save_evaluation(
    clips: list[Clip],
    config: dict,
) -> Path:
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    experiment = config["experiment"]
    conditions = experiment["conditions"]
    if not experiment.get("include_blur", True):
        conditions = [condition for condition in conditions if condition != "blurred"]
    results, failures = evaluate(
        clips=clips,
        models=config["models"],
        target_labels=config["classes"],
        seeds=experiment["seeds"],
        conditions=conditions,
        frames_per_clip=config["dataset"]["frames_per_clip"],
        device_name=experiment.get("device", "auto"),
    )
    results.to_csv(output_dir / "predictions.csv", index=False)
    failures.to_csv(output_dir / "failures.csv", index=False)
    return output_dir / "predictions.csv"
