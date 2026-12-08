from pathlib import Path

import yaml
from action_probe.v2.runner import _normalize_ssv2_label


def test_v2_keeps_v1_classes_and_freezes_mapping_quality():
    config = yaml.safe_load(Path("configs/v2.yaml").read_text(encoding="utf-8"))
    v1 = {
        "Archery", "BenchPress", "BoxingPunchingBag", "PlayingGuitar", "PlayingPiano",
        "TaiChi", "TennisSwing", "VolleyballSpiking", "BasketballDunk", "GolfSwing",
    }
    assert v1 <= set(config["classes"])
    assert "BreastStroke" in config["classes"]
    assert "CricketBowling" not in config["classes"]
    assert "FrontCrawl" not in config["classes"]
    assert "JumpingJack" not in config["classes"]
    assert len(config["classes"]) == 40
    assert sum(x["mapping_quality"] == "clean" for x in config["classes"].values()) == 31
    assert sum(x["mapping_quality"] == "approximate" for x in config["classes"].values()) == 9
    assert config["dataset"]["clips_per_class"] == 25


def test_ssv2_pair_groups_have_exact_configured_sizes_and_bracketed_labels():
    config = yaml.safe_load(Path("configs/v2.yaml").read_text(encoding="utf-8"))
    assert len(config["ssv2"]["reversal_pairs"]) == 11
    assert len(config["ssv2"]["outcome_pairs"]) == 10
    assert all(len(pair) == 2 for group in ("reversal_pairs", "outcome_pairs")
               for pair in config["ssv2"][group])
    assert all("[something]" in label for group in ("reversal_pairs", "outcome_pairs")
               for pair in config["ssv2"][group] for label in pair)


def test_ssv2_dataset_placeholders_match_model_brackets():
    assert _normalize_ssv2_label("Moving [part] of [something]") == "moving part of something"
    assert _normalize_ssv2_label("Putting [number of] [something] onto [something]") == (
        "putting number of something onto something"
    )
