from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def make_plots(output_dir: str | Path) -> list[Path]:
    directory = Path(output_dir)
    summary_path = directory / "summary.csv"
    class_path = directory / "per_class_accuracy.csv"
    if not summary_path.is_file() or not class_path.is_file():
        raise FileNotFoundError("Run analysis before generating plots")
    summary = pd.read_csv(summary_path)
    per_class = pd.read_csv(class_path)

    paths: list[Path] = []
    figure, axis = plt.subplots(figsize=(9, 5))
    conditions = list(dict.fromkeys(summary["condition"]))
    models = list(dict.fromkeys(summary["model"]))
    positions = range(len(conditions))
    width = 0.8 / max(len(models), 1)
    for model_index, model in enumerate(models):
        subset = summary[summary["model"] == model].set_index("condition").reindex(conditions)
        offset = (model_index - (len(models) - 1) / 2) * width
        axis.bar(
            [position + offset for position in positions],
            subset["mean_accuracy"],
            width=width,
            yerr=[
                subset["mean_accuracy"] - subset["ci95_low"],
                subset["ci95_high"] - subset["mean_accuracy"],
            ],
            capsize=3,
            label=model,
        )
    axis.set_xticks(list(positions), conditions, rotation=20, ha="right")
    axis.set_ylim(0, 1)
    axis.set_ylabel("Closed-set top-1 accuracy")
    axis.set_title("Accuracy by frame intervention (95% seed-level t intervals)")
    axis.legend()
    figure.tight_layout()
    path = directory / "accuracy_by_condition.png"
    figure.savefig(path, dpi=180)
    plt.close(figure)
    paths.append(path)

    corruption_families = {
        "Gaussian noise": ["noise_s1", "noise_s2", "noise_s3"],
        "Blur": ["blur_s1", "blur_s2", "blur_s3"],
        "Brightness/contrast": [
            "photometric_s1",
            "photometric_s2",
            "photometric_s3",
        ],
    }
    if any(
        condition in conditions
        for family in corruption_families.values()
        for condition in family
    ):
        figure, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
        for axis, (family, family_conditions) in zip(
            axes, corruption_families.items()
        ):
            for model in models:
                subset = (
                    summary[summary["model"] == model]
                    .set_index("condition")
                    .reindex(["original"] + family_conditions)
                )
                axis.errorbar(
                    range(len(subset)),
                    subset["mean_accuracy"],
                    yerr=[
                        subset["mean_accuracy"] - subset["ci95_low"],
                        subset["ci95_high"] - subset["mean_accuracy"],
                    ],
                    marker="o",
                    capsize=3,
                    label=model,
                )
            axis.set_xticks(range(4), ["original", "s1", "s2", "s3"])
            axis.set_title(family)
            axis.set_ylim(0, 1)
            axis.grid(alpha=0.3)
        axes[0].set_ylabel("Closed-set top-1 accuracy")
        axes[0].legend()
        figure.suptitle(
            "Corruption robustness by severity (95% seed-level t intervals)"
        )
        figure.tight_layout()
        path = directory / "corruption_robustness.png"
        figure.savefig(path, dpi=180)
        plt.close(figure)
        paths.append(path)

    class_summary = (
        per_class.groupby(["model", "condition", "class"], as_index=False)
        .agg(accuracy=("accuracy", "mean"))
    )
    for model in models:
        subset = class_summary[
            (class_summary["model"] == model)
            & (class_summary["condition"].isin(["original", "shuffled"]))
        ]
        pivot = subset.pivot(index="class", columns="condition", values="accuracy")
        if not {"original", "shuffled"}.issubset(pivot.columns):
            continue
        difference = (pivot["original"] - pivot["shuffled"]).sort_values()
        figure, axis = plt.subplots(figsize=(8, max(4, 0.35 * len(difference))))
        difference.plot.barh(ax=axis, color="#4472C4")
        axis.axvline(0, color="black", linewidth=0.8)
        axis.set_xlabel("Original accuracy - shuffled accuracy")
        axis.set_title(f"Per-class motion reliance: {model}")
        figure.tight_layout()
        path = directory / f"per_class_motion_reliance_{model}.png"
        figure.savefig(path, dpi=180)
        plt.close(figure)
        paths.append(path)
    return paths
