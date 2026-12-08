#!/usr/bin/env python3
"""Run evaluation, analysis, and plots from the repository root."""

import argparse
import logging
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent / "src"))

from action_probe.analysis import save_summaries
from action_probe.config import load_config
from action_probe.data import build_test_clips
from action_probe.evaluate import save_evaluation
from action_probe.visualize import make_plots


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--max-videos-per-class", type=int, default=None,
                        help="Override the configured per-class cap (default v2: 25)")
    parser.add_argument("--resume-ssv2", action="store_true",
                        help="Resume v2 after UCF scoring using results/v2/ucf_predictions.csv")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    config = load_config(args.config)
    if config.get("version") == 2:
        from action_probe.v2.runner import run
        run(config, args.max_videos_per_class, resume_ssv2=args.resume_ssv2)
        return
    dataset = config["dataset"]
    clips = build_test_clips(
        video_root=dataset["root"],
        test_list=dataset["test_list"],
        class_names=list(config["classes"]),
        clips_per_class=dataset["clips_per_class"],
        selection_seed=dataset["selection_seed"],
    )
    prediction_path = save_evaluation(clips, config)
    output_dir = config["output_dir"]
    save_summaries(prediction_path, output_dir)
    plots = make_plots(output_dir)
    print(f"Experiment complete. CSV results and plots are in {output_dir}/")
    for path in plots:
        print(f"  {path}")


if __name__ == "__main__":
    main()
