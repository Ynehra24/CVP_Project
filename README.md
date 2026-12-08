# Automated Fine Leaf Content (FLC%) Estimation in Tea Leaves

**SAM3 Segmentation (`facebook/sam3`) + Dual Ballometric- and Gravimetric-Inspired Mathematical Proxies**  
**Authors:** Trinav Talukdar · Yatharth Nehra · CSAI, Plaksha University

> **Epistemic Clarification:** No public tea dataset pairs overhead photographs with physical analytical-balance weights or Tocklai Ballometric readings. Every FLC% output in this repository is a **transparent, reproducible image-derived mathematical proxy**, not a calibrated physical mass measurement.

---

## 1. Problem Statement & Midterm Architectural Pivot

Manual Fine Leaf Content ($\mathrm{FLC\%} = 100 \times \frac{W_{\text{fine}}}{W_{\text{fine}} + W_{\text{coarse}}}$) assessment takes **15–30 minutes per lot**, is **destructive**, and varies across graders. Industry uses two physical protocols:
- **Gravimetric Method:** Separate fine (bud, `1+B`, `2+B`) and coarse (`3+B`, mature leaf, banji, stalk) shoots and weigh both on a precision balance.
- **Ballometric Method (Tocklai TRA):** Weigh a shoot sample against 100 standard metal balls/coins, separate fine vs. coarse, and weigh the fine fraction against that reference (mass-referenced sorting, not unweighted counting).

### Why We Pivoted from YOLOv8 to SAM3
1. **Midterm YOLOv8 Failure:** Stage 1 trained on `1,080` public images ([`tea-owzom-e2yqt`](https://universe.roboflow.com/tea-buds/tea-owzom-e2yqt), `1280 px`, Mosaic+Mixup, `lr=1e-3`) detected shoots, but Stage 2 fine-tuning on `17` local images (`12` train / `3` val / `2` test, `lr=1e-4`) caused **catastrophic forgetting and 0 test detections**.
2. **Bounding-Box Background Inflation:** Axis-aligned COCO bounding boxes include **~65% empty background** (median `extent_fill_ratio` is only `0.337` for fine and `0.355` for coarse shoots).

---

## 2. Dataset Audit & Leakage Control

- **Primary Dataset:** [`tea project.v2i.coco`](https://universe.roboflow.com/dhanush-p16xw/tea-project) (`CC BY 4.0`, `640×640 px` stretched RGB, EXIF stripped, bounding boxes only, zero ground-truth polygons).
- **Zero Stem Leakage:** Grouping by base stem prefix confirms zero shared stems across `train`, `valid`, and `test`.
- **Train Deduplication:** `train` contains each stem twice (`2.00×` Roboflow augmentation). Primary cohort benchmarks deduplicate to `is_unique_stem_rep1` (**3,313 unique stems**, **16,302 primary annotations**: `7,213` fine + `9,089` coarse). Two empty `train` images (`id=296, 3215`) and one `unsure`-only `test` image (`id=328`) are excluded (`3,311` valid primary images at $t=0.5$).

| Split | Images | Unique Stems | Fine | Coarse | Touching | Unsure | Total Boxes |
|---|---:|---:|---:|---:|---:|---:|---:|
| `train` (2.00× aug.) | 4,640 | 2,320 | 10,112 | 12,622 | 102 | 1,746 | 24,582 |
| `valid` | 664 | 664 | 1,449 | 1,870 | 9 | 241 | 3,569 |
| `test` | 329 | 329 | 708 | 908 | 2 | 144 | 1,762 |
| **Total** | **5,633** | **3,313** | **12,269** | **15,400** | **113** | **2,131** | **29,913** |

---

## 3. SAM3 Segmentation Pipeline (V1 → V4)

Each COCO bounding box + text prompt `"tea leaf"` is passed to `facebook/sam3` (`200` DETR queries/box, `score > 0.05` $\approx 102.46$ candidates/box), ranked by $\text{rank\_score}_q = c_q \cdot \max(\text{IoU}(B_q, B_{\text{prompt}}), 10^{-6})^{1.0}$.

| Version | Scope | Key Changes & Fixes |
|---|---|---|
| **V1** (`tea_flc_pipelineV1/`) | 5 images ($t=0.5$) | Recomputed ViT+Text per box; 6 NumPy features; coerced 0-area boxes to `1×1` |
| **V2** (`tea_flc_pipelineV2/`) | 100 images ($t=0.3..0.7$) | Added `clip_coco_bbox` zero-area guard + 10 OpenCV features; 5× `post_process` ($\sim 510$ masks/box) + $O(N^2)$ CSVs |
| **V3** (`tea_flc_pipelineV3/`) | 4,640 `train` (24,582 boxes) | Cached text 1×/run + ViT 1×/image (`get_vision_features`) + $O(N)$ shards (`18h 20m 50s`, `24,581/24,582` ok); 60 candidate switches + border `floodFill` inversion |
| **V4** (`tea_flc_pipelineV4/`) | 992 `valid+test` (5,326 boxes) | Explicit `torch.mps.synchronize()`, scalar box ranking (0 mask interp.), top-1 bilinear upsample once, locked `candidate_index` across $t$, 1 px `floodFill` pad (`2h 54m 19s`, `5,326/5,326` ok; **99.997%** combined yield) |

### Stage-by-Stage Visual Walkthrough (`folder-leaf-57-74`)

| 1. Raw `640×640` Input | 2. COCO Box Prompts | 3. SAM3 Union Overlay ($t=0.5$) | 4. SAM3 Instance Masks ($t=0.5$) |
|---|---|---|---|
| ![Raw](final_report/figures/pipeline_stages/ex1_01_original.jpg) | ![Boxes](final_report/figures/pipeline_stages/ex1_02_coco_boxes.jpg) | ![Union](final_report/figures/pipeline_stages/ex1_03_sam3_union_t05.jpg) | ![Instances](final_report/figures/pipeline_stages/ex1_04_sam3_instances_t05.jpg) |

### Locked Threshold Sweep ($t = 0.3, 0.4, 0.5, 0.6, 0.7$) & Diagnostics

![Threshold Sweep](final_report/figures/pipeline_stages/threshold_sweep_example1.jpg)

| Sole V3 Failure (`id=987, ann=5246`) | V3 Border `floodFill` Bug (Fixed V4) | Fine/Coarse Overlap (`M3a` vs `M3b`) | Low Mask-to-BBox Fill Ratio |
|---|---|---|---|
| ![Failure](final_report/figures/diagnostics/v3_failure_987.jpg) | ![Border Bug](final_report/figures/diagnostics/high_fill_ratio_1729.jpg) | ![Overlap](final_report/figures/diagnostics/fine_coarse_overlap_2578.jpg) | ![Low Fill](final_report/figures/diagnostics/low_fill_ratio_2402.jpg) |

### V3 (`train`) vs. V4 (`valid+test`) Cross-Comparison

| V3 (`train`) BBox vs. Mask Area | V4 (`valid+test`) BBox vs. Mask Area | V3 Threshold Sensitivity | V4 Threshold Sensitivity |
|---|---|---|---|
| ![V3 Area](final_report/figures/v3_v4_cross/v3_bbox_vs_mask_area.jpg) | ![V4 Area](final_report/figures/v3_v4_cross/v4_bbox_vs_mask_area.jpg) | ![V3 Thr](final_report/figures/v3_v4_cross/v3_threshold_sensitivity.jpg) | ![V4 Thr](final_report/figures/v3_v4_cross/v4_threshold_sensitivity.jpg) |

---

## 4. Particle Morphometry (`16,301` Primary Particles)

Across `7,212` fine and `9,089` coarse segmented leaves, **size separates classes strongly** (coarse mean area `+42.8%`, $p < 10^{-100}$, Cliff's $\delta = -0.2445$), whereas **shape is statistically indistinguishable** (`aspect_ratio` $p=0.54$, `solidity` $p=0.19$).

![Geometry Extraction](final_report/figures/geometry_examples/geom_example_01_train.jpg)

| Effect Sizes (Cliff's $\delta$) | Particle Size Distributions | Fine vs. Coarse Geometry |
|---|---|---|
| ![Effect Sizes](final_report/figures/graphs/morphometric_effect_sizes.jpg) | ![PSD](final_report/figures/graphs/particle_size_distributions.jpg) | ![Geometry](final_report/figures/graphs/fine_coarse_geometry.jpg) |

---

## 5. Dual-Method Framework (`tea_flc_dual_method/`)

Running in `28.4 s` on the cached V3/V4 geometry:
- **Method A — Ballometric-Inspired (6 Estimators):** Evaluates Count ($w_i=1$), Equivalent Diameter ($D_{\mathrm{eq},i}$), Projected Area ($A_i$), PSD Sieve Terciles, PSD Quantile Rank, and the Geometry-Weighted Index $B_i = \tilde{A}_i^\alpha \tilde{S}_i^\beta \tilde{D}_i^\gamma \propto A_i^{p_{\mathrm{eff}}} S_i^\beta$ with $p_{\text{eff}} = \alpha + 0.5\gamma = 0.75$ under `median_ratio_scaled` defaults ($\alpha=\beta=\gamma=0.5$).
- **Method B — Gravimetric-Inspired (8 Estimators):** Models relative mass $M_i = k_{\text{class}(i)} (A_i / A_{\text{ref}})^\alpha (\text{Shape}_i)^\beta$ (scale $s^{2\alpha}$ cancels inside each photo): **B1** planar ($\alpha=1.0$) vs. 3D isometric allometry ($\alpha=1.5$), **B2** shape-corrected (`solidity`, `1/aspect_ratio`, $<0.34\text{ pp}$ shift), and **B3** dimensionless density–thickness ratio $r = (\rho_f t_f)/(\rho_c t_c) \in \{0.75, 1.00, 1.25\}$.

| Per-Image Comparison (`train`) | Per-Image Comparison (`valid`) |
|---|---|
| ![Train Overlay](final_report/figures/comparison_overlays/comparison_overlay_01_train.jpg) | ![Valid Overlay](final_report/figures/comparison_overlays/comparison_overlay_05_valid.jpg) |

---

## 6. Complete 18-Estimator Benchmark, Sensitivity & Robustness

| Track | Estimator | Pooled FLC% | 95% Bootstrap CI | Mean % | Median % |
|---|---|---:|---|---:|---:|
| Baseline | `M1_annotation_count` | **44.25%** | `[43.33, 45.13]` | 42.81% | 40.00% |
| Baseline | `M2_bbox_area` | **37.36%** | `[36.39, 38.30]` | 38.75% | 36.64% |
| Baseline | `M3a_sam3_mask_union` | **35.65%** | `[34.66, 36.66]` | 37.49% | 33.33% |
| Baseline | `M3b_sam3_mask_instance_sum` | **35.73%** | `[34.73, 36.73]` | 37.52% | 33.46% |
| Ballometric | `ballometric_count_proportion` | **44.24%** | `[43.32, 45.12]` | 42.80% | 40.00% |
| Ballometric | `ballometric_psd_sieve_weighted` | **41.03%** | `[40.11, 41.94]` | 40.71% | 39.68% |
| Ballometric | `ballometric_equiv_diameter_weighted` | **39.86%** | `[38.96, 40.79]` | 39.87% | 38.41% |
| Ballometric | `ballometric_psd_rank_weighted` | **38.21%** | `[37.26, 39.18]` | 38.72% | 36.84% |
| Ballometric | `ballometric_geometry_weighted_index` | **37.67%** | `[36.69, 38.67]` | 38.64% | 35.25% |
| Ballometric | `ballometric_projected_area_weighted` | **35.73%** | `[34.73, 36.73]` | 37.52% | 33.46% |
| Gravimetric | `gravimetric_b1_planar_a10` | **35.73%** | `[34.73, 36.73]` | 37.52% | 33.46% |
| Gravimetric | `gravimetric_b1_allometric_a15` | **31.96%** | `[30.76, 33.18]` | 35.77% | 29.31% |
| Gravimetric | `gravimetric_b2_shape_solidity_a10_b05` | **35.63%** | `[34.59, 36.70]` | 37.56% | 32.58% |
| Gravimetric | `gravimetric_b2_shape_solidity_a15_b05` | **31.91%** | `[30.61, 33.21]` | 35.84% | 28.57% |
| Gravimetric | `gravimetric_b2_shape_inv_ar_a10_b05` | **35.54%** | `[34.52, 36.60]` | 37.33% | 32.92% |
| Gravimetric | `gravimetric_b3_thickness_r075` | **29.42%** | `[28.52, 30.34]` | 33.35% | 27.38% |
| Gravimetric | `gravimetric_b3_thickness_r100` | **35.73%** | `[34.73, 36.73]` | 37.52% | 33.46% |
| Gravimetric | `gravimetric_b3_thickness_r125` | **41.00%** | `[39.94, 42.05]` | 40.86% | 38.59% |

| 18-Estimator Comparison | Per-Image FLC% Distributions |
|---|---|
| ![Estimator Comparison](final_report/figures/graphs/estimator_comparison.jpg) | ![FLC Distributions](final_report/figures/graphs/flc_distributions.jpg) |

| Parameter Sensitivity Heatmaps | 1D Sensitivity Curves ($r, \alpha$) |
|---|---|
| ![Heatmaps](final_report/figures/graphs/parameter_heatmaps.jpg) | ![Sensitivity](final_report/figures/graphs/sensitivity_curves.jpg) |

| Split & Threshold Robustness ($\le 1.03\text{ pp}$) | Label Ambiguity Bounds ($\sim 7.5\text{ pp}$) |
|---|---|
| ![Robustness](final_report/figures/graphs/robustness_analysis.jpg) | ![Ambiguity](final_report/figures/graphs/ambiguity_analysis.jpg) |

---

## 7. Repository Structure & Usage

```text
CVP_Project/
├── tea_flc_pipelineV1/ ... V4/   # SAM3 box-prompted segmentation pipeline evolution
├── tea_flc_dual_method/          # Downstream Ballometric & Gravimetric estimators + stats
│   ├── config.json
│   ├── particle_features.py
│   ├── ballometric_estimator.py
│   ├── gravimetric_estimator.py
│   ├── statistical_analysis.py
│   ├── plotting.py
│   └── run_all.py
├── final_report/                 # Self-contained LaTeX report + BibTeX + 3.4 MB figures
│   ├── report.tex
│   ├── references.bib
│   └── figures/
└── *.py                          # Exploratory SAM3 / box-scale / thresholding scripts
```

### Run Downstream Dual-Method Analysis
```bash
./sam3-env/bin/python -m tea_flc_dual_method.run_all
```

### Compile the LaTeX Report
```bash
cd final_report
pdflatex report.tex && bibtex report && pdflatex report.tex && pdflatex report.tex
```

---

## 8. References
- **Dataset (`tea project.v2i.coco`):** [Roboflow Universe (`dhanush-p16xw/tea-project`, CC BY 4.0)](https://universe.roboflow.com/dhanush-p16xw/tea-project)
- **Midterm Base Dataset:** [Roboflow Universe (`tea-buds/tea-owzom-e2yqt`)](https://universe.roboflow.com/tea-buds/tea-owzom-e2yqt)
- **SAM3 Model:** [`facebook/sam3`](https://huggingface.co/facebook/sam3)
- **Tea Grading Standards:** [Tocklai Tea Research Association](https://tocklai.org/tea-manufacture/) · [KKHSOU Standard of Plucking](https://kkhsou.ac.in/web/teaworld/page-details.php?name=Standard-of-Plucking&page=338b9a41fc6d045123b4534ea)
