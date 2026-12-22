from pathlib import Path

import pandas as pd

# Two-sided 95% Student-t critical value for df=2 (three seed replicates).
_T_95_DF2 = 4.3026527297


def summarize(results: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return seed accuracy, seed-level class accuracy, and condition summaries."""
    required = {"model", "seed", "condition", "true_class", "correct"}
    missing = required - set(results.columns)
    if missing:
        raise ValueError(f"Prediction table is missing columns: {', '.join(sorted(missing))}")
    if results.empty:
        raise ValueError("Cannot summarize an empty prediction table")

    seed_accuracy = (
        results.groupby(["model", "seed", "condition"], as_index=False)
        .agg(accuracy=("correct", "mean"), n=("correct", "size"))
    )
    per_class = (
        results.groupby(["model", "seed", "condition", "true_class"], as_index=False)
        .agg(accuracy=("correct", "mean"), n=("correct", "size"))
        .rename(columns={"true_class": "class"})
    )
    summary = (
        seed_accuracy.groupby(["model", "condition"], as_index=False)
        .agg(
            mean_accuracy=("accuracy", "mean"),
            seed_std=("accuracy", "std"),
            n_seeds=("accuracy", "count"),
            n_predictions=("n", "sum"),
        )
    )
    summary["ci95_low"] = (
        summary["mean_accuracy"]
        - _T_95_DF2 * summary["seed_std"] / summary["n_seeds"].pow(0.5)
    ).clip(lower=0)
    summary["ci95_high"] = (
        summary["mean_accuracy"]
        + _T_95_DF2 * summary["seed_std"] / summary["n_seeds"].pow(0.5)
    ).clip(upper=1)
    original = (
        summary[summary["condition"] == "original"]
        .set_index("model")["mean_accuracy"]
    )
    shuffled = (
        summary[summary["condition"] == "shuffled"]
        .set_index("model")["mean_accuracy"]
    )
    # NaN when a run has no shuffled condition (e.g. the corruption arm).
    summary["motion_reliance"] = summary["model"].map(original - shuffled)
    summary["accuracy_drop_vs_original"] = (
        summary["model"].map(original) - summary["mean_accuracy"]
    )
    return seed_accuracy, per_class, summary


def save_summaries(prediction_csv: str | Path, output_dir: str | Path) -> None:
    results = pd.read_csv(prediction_csv)
    seed_accuracy, per_class, summary = summarize(results)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    seed_accuracy.to_csv(destination / "seed_accuracy.csv", index=False)
    per_class.to_csv(destination / "per_class_accuracy.csv", index=False)
    summary.to_csv(destination / "summary.csv", index=False)
