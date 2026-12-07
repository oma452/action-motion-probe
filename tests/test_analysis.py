import pandas as pd
import pytest

from action_probe.analysis import summarize


def test_motion_reliance_is_baseline_minus_shuffled():
    rows = []
    for seed, base, shuffled in [(1, 1, 0), (2, 1, 0), (3, 0, 0)]:
        rows.extend(
            [
                {"model": "m", "seed": seed, "condition": "original", "true_class": "a", "correct": base},
                {"model": "m", "seed": seed, "condition": "shuffled", "true_class": "a", "correct": shuffled},
            ]
        )
    _, _, summary = summarize(pd.DataFrame(rows))
    motion = summary.set_index("condition").loc["original", "motion_reliance"]
    assert motion == pytest.approx(2 / 3)


def test_empty_results_are_rejected():
    frame = pd.DataFrame(columns=["model", "seed", "condition", "true_class", "correct"])
    with pytest.raises(ValueError, match="empty"):
        summarize(frame)
