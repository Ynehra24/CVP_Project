# Tea FLC Pipeline V4 — Clean Unaugmented Splits & Consistent Thresholding

`run_experiments.py` is the V4 entry point. Default input combines the clean,
unaugmented `valid` + `test` splits of `~/Downloads/tea project.v2i.coco`
(`992` primary-labelled images, or `993` with `--include-all-images`), and
writes outputs to `~/Downloads/TEA_FLC_VALID_TEST_V4`.

## Run from the repository root

```sh
PYTORCH_ENABLE_MPS_FALLBACK=1 sam3-env/bin/python -m tea_flc_pipelineV4.run_experiments
```

To resume an interrupted run:

```sh
PYTORCH_ENABLE_MPS_FALLBACK=1 sam3-env/bin/python -m tea_flc_pipelineV4.run_experiments --resume
```

## Monitor progress from another terminal

Live JSON status + ETA (one-shot, or loop every 5s):

```sh
cat ~/Downloads/TEA_FLC_VALID_TEST_V4/checkpoints/progress.json
```

```sh
while true; do clear; cat ~/Downloads/TEA_FLC_VALID_TEST_V4/checkpoints/progress.json; sleep 5; done
```

Or stream the pipeline log:

```sh
tail -f ~/Downloads/TEA_FLC_VALID_TEST_V4/logs/pipeline.log
```

## Key V4 fixes over V3

- **Multi-split loader without ID collisions:** Remaps Roboflow per-split
  `image_id`/`annotation_id` (which reset to 0 in every split) while keeping
  `source_split`, `source_image_id`, and `source_annotation_id`.
- **Single-candidate consistency + ~100× faster post-processing:** Ranks
  candidates once, interpolates only the chosen probability mask once, and
  evaluates thresholds 0.3–0.7 on that locked candidate (eliminating V3's
  60-annotation candidate-switching bug and ~4h redundant mask interpolation).
- **Accurate MPS timing:** Synchronizes MPS/CUDA around vision encoding and
  per-box decoding.
- **Safe hole filling:** Zero-pads before `cv2.floodFill` so masks touching
  `(0, 0)` cannot invert background pixels.
- **Roboflow deduplication option:** `--deduplicate-roboflow` strips
  `.rf.<hash>` suffixes when running on augmented `train` splits.
