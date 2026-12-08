import pandas as pd

from action_probe.v2.statistics import holm_adjust, paired_mcnemar, video_bootstrap


def test_holm_adjust_monotonic_and_capped():
    assert holm_adjust([.01, .04, .03]) == [.03, .06, .06]


def test_video_bootstrap_and_paired_test_use_video_units():
    rows = []
    for video in range(8):
        rows.extend([
            {"model":"m", "video":str(video), "true_class":"a" if video < 4 else "b", "condition":"original", "top1_correct":1, "p_true_drop":0.},
            {"model":"m", "video":str(video), "true_class":"a" if video < 4 else "b", "condition":"shuffled", "top1_correct":int(video % 2 == 0), "p_true_drop":.2},
        ])
    frame = pd.DataFrame(rows)
    ci = video_bootstrap(frame, "top1_correct", 100, seed=1)
    assert set(ci.n_videos) == {8}
    assert len(paired_mcnemar(frame)) == 1
