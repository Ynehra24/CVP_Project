# Tea FLC Pipeline V2

`run_experiments.py` is the maintained entry point. It preserves V1 as a
reference and executes the required fixed-sample SAM3 threshold study.

Run from the repository root with the required environment:

```sh
PYTORCH_ENABLE_MPS_FALLBACK=1 sam3-env/bin/python -m tea_flc_pipelineV2.run_experiments
```

Default input is the discovered training split at
`~/Downloads/tea project.v2i.coco/train`; default output is
`~/Downloads/TEA_FLC_FINAL_EXPERIMENTS`.

V2 samples existing fine/coarse-labelled images with seed 42, records the
selection, and processes SAM3 once per annotated particle. The same raw model
output is post-processed at thresholds 0.3–0.7 so only the mask threshold
changes. The runner checkpoints after each whole image; use `--resume` only
for the same interrupted configuration and sample.

The COCO source includes boxes but no usable polygon masks. Consequently, V2
reports FLC estimates and threshold sensitivity but does not fabricate IoU,
Dice, precision, recall, or segmentation-accuracy metrics.
