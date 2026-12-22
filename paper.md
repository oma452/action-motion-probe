# Do Video Action Models Use Motion? A Frame-Perturbation Probe

## Abstract

This project specifies a controlled probe of whether pretrained video
classifiers use temporal information when recognizing human actions. The
evaluation compares Kinetics-400-pretrained R(2+1)D-18 and MViT-V2-S on a
reproducibly selected subset of UCF101 split 1. Each test clip is evaluated
with its original frame order, shuffled frames, one repeated frame, reversed
order, and optionally spatially blurred frames. The main estimand is the
difference between original and shuffled closed-set top-1 accuracy. On 397
selected videos, MViT-V2-S scored 100.00% on original clips and 99.83% on
shuffled clips (a 0.17 percentage-point gap); R(2+1)D-18 scored 95.21% and
93.20%, respectively (a 2.02-point gap). These results describe one split
and a closed-set ten-label evaluation, and do not establish motion
understanding.

## Motivation and research questions

Video models can exploit both appearance (objects, scene, pose) and temporal
structure (direction, speed, and frame-to-frame change). A high score on an
ordinary video benchmark does not establish that the model uses motion:
actions with distinctive objects or poses may be recognized from a still
image. Frame interventions provide a simple diagnostic. Shuffling preserves
the sampled frames and therefore much of their appearance while disrupting
their temporal ordering. Repeating one frame removes temporal variation.
Reversal preserves the frames but changes direction. These interventions
are probes rather than causal isolation: shuffling can create implausible
temporal transitions, and a model can respond to those artifacts.

The questions are: (1) does temporal permutation reduce accuracy relative
to the original clip; (2) do the two architectures differ in this reduction;
and (3) which selected classes retain accuracy without the original temporal
order?

## Data and models

The default configuration selects ten UCF101 classes with corresponding
Kinetics-400 labels and uses the official split-1 test list. At most 50
videos per class are selected using a fixed selection seed; thus the
evaluation is bounded at 500 videos and is practical for a free Colab GPU.
The sampled clip contains 16 frames evenly spaced across each decoded video.
Users must obtain UCF101 from its official distribution and follow its
terms. The small official split-list archive is downloaded separately.

Both classifiers use the unmodified torchvision Kinetics-400 pretrained
weights. No model parameters are trained or fine-tuned. For a meaningful
UCF101 top-1 measure without training, logits are restricted to configured
Kinetics labels that match each UCF101 class. This is a closed-set transfer
evaluation, not the models' ordinary 400-way Kinetics prediction and not a
standard 101-way UCF101 benchmark. Configuration validation fails if a
requested category is absent from a model's pretrained label map.

## Experimental protocol and analysis

For each fixed set of clips, model, and random seed, the pipeline evaluates:
(a) original order; (b) a seeded random permutation of the 16 frames; (c) the
middle frame repeated 16 times; (d) reversed order; and (e) a 5-by-5 spatial
mean blur applied independently to each frame. The first four conditions
are required; blur is configurable. Seeds affect frame permutations. They
do not resample the test videos or create independent data samples.

Top-1 accuracy is computed per model, condition, and seed, then averaged
across the three configured seeds. Reported 95% intervals use a two-sided
Student-t critical value with two degrees of freedom on those seed-level
accuracies. Since only three seeds are used and videos are shared between
seeds, these intervals describe variability from the random perturbation,
not population uncertainty over videos. Per-class accuracy is averaged over
seeds. Motion reliance is defined as original accuracy minus shuffled
accuracy; positive values indicate sensitivity to temporal order under this
intervention, not proof of motion understanding. Reversed-order results
help distinguish order sensitivity from direction sensitivity.

## Results

The experiment was run on 2026-12-08 using a free Google Colab T4 GPU,
PyTorch 2.14.1+cu130, torchvision 0.29.1+cu130, and PyAV 19.0.2. The official
split-1 test list provided 397 selected videos across the ten configured
classes. Both models produced predictions for all 397 videos, three seeds,
and five conditions, for 11,910 predictions total. The failures file contained
no decode or inference failures.

| Model | Original | Shuffled | Repeated | Reversed | Blurred | Original − shuffled |
|---|---:|---:|---:|---:|---:|---:|
| MViT-V2-S | 100.00% | 99.83% | 92.44% | 99.75% | 98.49% | 0.17 pp |
| R(2+1)D-18 | 95.21% | 93.20% | 88.67% | 94.96% | 93.20% | 2.02 pp |

The 95% seed-level t interval for shuffled accuracy was 99.47–100.00% for
MViT-V2-S and 89.89–96.51% for R(2+1)D-18. The intervals for the other
condition means collapse to their means because all three seed accuracies
were identical. The intervals describe shuffle-seed variability over shared
videos, not uncertainty over videos or official splits. Both models retained
high closed-set accuracy after shuffling, while repeated-frame accuracy was
lower. The observed original-minus-shuffled gaps indicate sensitivity to
frame-order intervention, not proof of motion understanding. The small gaps
on this bounded subset are consistent with substantial appearance cues, but
the interventions do not isolate appearance from motion.

![Closed-set accuracy by frame intervention](results/accuracy_by_condition.png)

![MViT-V2-S per-class original-minus-shuffled accuracy](results/per_class_motion_reliance_mvit_v2_s.png)

![R(2+1)D-18 per-class original-minus-shuffled accuracy](results/per_class_motion_reliance_r2plus1d_18.png)

The tracked summary table and per-class values are available in
`results/summary.csv` and `results/per_class_accuracy.csv`.

## Corruption-robustness arm (built, not yet run)

To complement the temporal interventions, a corruption arm reuses the same
397 selected clips, both models, three seeds, and closed-set scoring, and
applies per-frame image corruptions at three severities: Gaussian noise
(sigma 10/25/50 on the 0–255 scale, independent draws per clip and seed),
spatial mean blur (kernel 5/9/15; the mildest uses the v1 blurred
kernel with replicate instead of zero border padding), and brightness/contrast shift (contrast 0.85/0.70/0.50 around the
per-frame mean, brightness +10/+20/+30). With the original condition this is
23,820 predictions. The estimand is accuracy drop versus original at each
severity: how much of the appearance signal the models rely on survives image
degradation. Configuration: `configs/corruption.yaml`; Colab notebook:
`notebooks/corruption_robustness_colab.ipynb`; outputs:
`results/corruption/`.

**Pending execution.** No corruption numbers are reported until the run
generates `results/corruption/summary.csv` and the failures file has been
inspected.

## Version 2 (planned, not yet run): broader labels and order-sensitive actions

### Question and setup

Version 2 preserves the v1 code and results, while asking whether stronger
full-label and motion-centered evaluations change the picture. UCF101 split 1
uses 40 configured classes (31 clean Kinetics label matches and 9 approximate
semantic matches), with a default cap of 25 videos per class. All ten v1
classes are included. R(2+1)D-18, MViT-V2-S, and a Kinetics VideoMAE checkpoint
are evaluated over their complete Kinetics output spaces for top-1/top-5, as
well as over the union of mapped labels for a comparable closed-set score.
Acceptable labels are fixed in `configs/v2.yaml` before inference and checked
exactly against each model's own label metadata.

Something-Something V2 validation videos are evaluated with the public
`MCG-NJU/videomae-base-finetuned-ssv2` model. The configured reversal group
contains directional or order-reversing label pairs; the outcome group
contains pairs where reversal is not an opposite action. The first group
reports baseline opposite predictions, conditional and unconditional
reversal flip rates, and strict paired-label rates. Push/pull additionally
counts any opposite-direction push or pull as a broad flip. The outcome group
reports pair-restricted accuracy for original, shuffled, repeated-frame, and
first-half-only inputs, without a reversal flip rate. SSv2 examples are capped
at 25 per label by default.

V2 UCF interventions include shuffled, reversed, repeated-frame, temporal
downsampling by two and four, shared-permutation 4×4 patch scrambling, and
frame differences. The SSv2 group-specific condition sets follow the pair
protocol above. Fixed seeds are used for selection and randomized
interventions, and decoded frame sequences are cached. Video-level bootstrap
intervals use 1,000 resamples. Exact paired McNemar tests compare original
with each condition, with Holm correction. Mean probability change for the
acceptable true-label set is included alongside accuracy.

Patch-scrambled and frame-difference inputs are out of distribution for
RGB-trained models. Their scores describe how much signal survives those
input changes; they are not pure estimates of motion reliance. The per-class
scatter plot therefore uses original-minus-shuffled and
original-minus-patch-scrambled accuracy as intervention contrasts, not as a
causal decomposition of appearance and motion. VideoMAE checkpoints are
licensed CC BY-NC 4.0; users should review the license terms.

### Results

**Pending execution.** Do not enter numbers here until `run_all.py
--config configs/v2.yaml` has completed and `results/v2/failures.csv`, the
summary CSVs, and plots have been inspected. Populate the table and figure
references only from generated result files.

| Dataset / model | Condition | Top-1 / pair accuracy | Top-5 | Mean true-label probability drop | 95% video-bootstrap CI |
|---|---|---:|---:|---:|---|
| Pending run | — | — | — | — | — |

Generated figures: UCF per-class motion/appearance signal-survival scatters
and the SSv2 reversal-flip-rate bar chart will be linked here after execution.

## Limitations and reproducibility

The probe uses one official split, a capped class-balanced subset, and a
closed-set projection of Kinetics labels. Results can depend on label
correspondence, clip sampling, decoding, and torchvision weight versions.
Spatial appearance and temporal information are not perfectly separated:
frame shuffling changes transition statistics, repeated frames alter input
statistics, and blur changes appearance. Three seeds provide only a rough
description of permutation variability. Stronger conclusions would require
multiple official splits, more examples, complementary motion-preserving
and appearance-preserving interventions, and uncertainty estimates that
resample videos as well as perturbations.

The code records package-based model weights, seed values, selected clip
paths, per-prediction outcomes, and failures as CSV files. The README
documents setup and execution.
