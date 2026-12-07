# Do Video Action Models Use Motion? A Frame-Perturbation Probe

## Abstract

This project specifies a controlled probe of whether pretrained video
classifiers use temporal information when recognizing human actions. The
evaluation compares Kinetics-400-pretrained R(2+1)D-18 and MViT-V2-S on a
reproducibly selected subset of UCF101 split 1. Each test clip is evaluated
with its original frame order, shuffled frames, one repeated frame, reversed
order, and optionally spatially blurred frames. The main estimand is the
difference between original and shuffled closed-set top-1 accuracy. The
repository implements the full pipeline, but no dataset-backed model
evaluation is recorded in this manuscript: result values must be generated
by running the experiment and are not inferred or fabricated here.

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

No experiment has been run as part of repository creation because the UCF101
video archive and GPU-backed inference were not available in the creation
environment. Consequently, this section intentionally contains no numerical
findings. After execution, use `outputs/summary.csv`,
`outputs/per_class_accuracy.csv`, and the generated PNG figures to report
the observed results. Do not interpret the example configuration or
expected trends as empirical evidence.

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
documents setup and execution. This project was developed with AI coding
assistance; all scientific interpretations and generated results should be
reviewed by the authors.
