# Tea FLC Pipeline V3 — cached vision features

`run_experiments.py` is the maintained entry point. It preserves V1 as a
reference and executes the required fixed-sample SAM3 threshold study.

Run from the repository root with the required environment:

```sh
PYTORCH_ENABLE_MPS_FALLBACK=1 sam3-env/bin/python -m tea_flc_pipelineV3.run_experiments
```

Default input is the discovered training split at
`~/Downloads/tea project.v2i.coco/train`; default output is
`~/Downloads/TEA_FLC_FULL_TRAIN_V3`.

V3 caches SAM3's vision features once per image and its text features once per
run, while retaining the established one-box-at-a-time candidate selection.
This prevents repeated image encoding for every annotation. The same raw model
output is post-processed at thresholds 0.3–0.7 so only the mask threshold
changes. The runner checkpoints after each whole image; use `--resume` only
for the same interrupted configuration and sample. Pass `--include-all-images
--sample-size 4640` for every available training image, including files with
no fine/coarse denominator.

The COCO source includes boxes but no usable polygon masks. Consequently, V3
reports FLC estimates and threshold sensitivity but does not fabricate IoU,
Dice, precision, recall, or segmentation-accuracy metrics.
