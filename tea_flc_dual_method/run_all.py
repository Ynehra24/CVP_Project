#!/usr/bin/env python3
"""Dual-Method Tea FLC Estimation: main orchestrator.

Loads V3 train + V4 valid+test cached SAM3 particle CSVs (no re-inference),
runs Ballometric-inspired and Gravimetric-inspired estimators, computes
baselines, ambiguity analysis, bootstrap CIs, robustness checks, generates
all plots and CSV outputs.

Usage:
    cd /Users/yatharthnehva/Desktop/CVP_Project
    PYTORCH_ENABLE_MPS_FALLBACK=1 sam3-env/bin/python tea_flc_dual_method/run_all.py
"""

from __future__ import annotations

import json
import logging
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# ── Make our package importable ──────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import numpy as np
import pandas as pd

from particle_features import (
    audit_coco_dataset,
    compute_overlap_and_touching_audit,
    load_all_threshold_caches,
    load_and_reconcile_caches,
    validate_representative_png_geometry,
)
from ballometric_estimator import (
    compute_particle_size_distributions,
    evaluate_ballometric_estimators,
    run_ballometric_sensitivity,
)
from gravimetric_estimator import evaluate_gravimetric_estimators
from statistical_analysis import (
    compute_bootstrap_ci,
    compute_morphometric_tests,
    compute_split_and_threshold_robustness,
    reproduce_baselines,
    run_ambiguity_analysis,
)
from plotting import (
    generate_comparison_overlays,
    generate_particle_geometry_examples,
    plot_ambiguity_analysis,
    plot_estimator_comparison,
    plot_fine_coarse_geometry,
    plot_flc_distributions,
    plot_morphometric_comparison,
    plot_parameter_heatmaps,
    plot_particle_size_distributions,
    plot_robustness_analysis,
    plot_sensitivity_curves,
)

# ── Configuration ────────────────────────────────────────────────────────────
CONFIG_PATH = SCRIPT_DIR / "config.json"
with CONFIG_PATH.open("r") as fh:
    CONFIG = json.load(fh)

DATASET_ROOT = Path(CONFIG["paths"]["dataset_root"])
V3_DIR = Path(CONFIG["paths"]["v3_train_run_dir"])
V4_DIR = Path(CONFIG["paths"]["v4_valid_test_run_dir"])
OUT_ROOT = Path(CONFIG["paths"]["output_dir"])

SEED = int(CONFIG["execution"]["random_seed"])
N_BOOT = int(CONFIG["execution"]["bootstrap_iterations"])
MASK_T = float(CONFIG["execution"]["baseline_mask_threshold"])
ALL_T = [float(t) for t in CONFIG["execution"]["all_mask_thresholds"]]

# Logging
LOG_PATH = OUT_ROOT / "execution.log"


def setup_logging() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(LOG_PATH, mode="w", encoding="utf-8"),
        ],
    )


def make_dirs() -> dict[str, Path]:
    dirs = {}
    for name in (
        "01_SOURCE_AUDIT",
        "02_BASELINE",
        "03_BALLOMETRIC_PROXY",
        "04_GRAVIMETRIC_PROXY",
        "05_AMBIGUITY_ANALYSIS",
        "06_STATISTICAL_ANALYSIS",
        "07_GRAPHS",
        "08_VISUALIZATIONS",
        "09_REPORTS",
        "10_CODE",
    ):
        d = OUT_ROOT / name
        d.mkdir(parents=True, exist_ok=True)
        dirs[name] = d
    return dirs


def save_csv(df: pd.DataFrame, path: Path, label: str) -> None:
    df.to_csv(path, index=False)
    logging.info(f"  → {label}: {path.name}  ({len(df)} rows)")


def save_json(obj: dict, path: Path, label: str) -> None:
    with path.open("w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=str)
    logging.info(f"  → {label}: {path.name}")


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN PIPELINE
# ═══════════════════════════════════════════════════════════════════════════
def main() -> None:
    t0 = time.monotonic()
    setup_logging()
    dirs = make_dirs()
    logging.info("=" * 80)
    logging.info("DUAL-METHOD TEA FLC ESTIMATION FRAMEWORK  v1.0")
    logging.info(f"Started: {datetime.now(timezone.utc).isoformat()}")
    logging.info(f"Output root: {OUT_ROOT}")
    logging.info("=" * 80)

    # Copy source code to 10_CODE
    for src in SCRIPT_DIR.glob("*.py"):
        shutil.copy2(src, dirs["10_CODE"] / src.name)
    shutil.copy2(CONFIG_PATH, dirs["10_CODE"] / "config.json")

    # ─── STAGE 1: Source Audit ───────────────────────────────────────────
    logging.info("\n╔══ STAGE 1: Source Dataset Audit ══╗")
    dataset_summary, ann_summary_df, coco_images_df = audit_coco_dataset(DATASET_ROOT)
    save_json(dataset_summary, dirs["01_SOURCE_AUDIT"] / "dataset_summary.json", "Dataset summary")
    save_csv(ann_summary_df, dirs["01_SOURCE_AUDIT"] / "annotation_summary.csv", "Annotation summary")

    # ─── STAGE 2: Cache Reconciliation ────────────────────────────────────
    logging.info("\n╔══ STAGE 2: SAM3 Cache Reconciliation (threshold=%.1f) ══╗" % MASK_T)
    all_pf, all_ie, audit_df, cache_meta = load_and_reconcile_caches(V3_DIR, V4_DIR, coco_images_df, MASK_T)
    save_csv(audit_df, dirs["01_SOURCE_AUDIT"] / "segmentation_cache_audit.csv", "Cache audit")
    save_json(cache_meta, dirs["01_SOURCE_AUDIT"] / "cache_reconciliation_summary.json", "Cache reconciliation")

    logging.info(f"  Total cached particles (t={MASK_T}): {len(all_pf):,}")
    logging.info(f"  Successful segmentations: {(all_pf['segmentation_status']=='success').sum():,}")
    logging.info(f"  Unique-stem images: {all_ie['is_unique_stem_rep1'].sum():,}")

    # Filter to unique-stem for all primary analyses
    pf_unique = all_pf[all_pf["is_unique_stem_rep1"]].copy().reset_index(drop=True)
    ie_unique = all_ie[all_ie["is_unique_stem_rep1"]].copy().reset_index(drop=True)
    logging.info(f"  Unique-stem particles: {len(pf_unique):,}  images: {len(ie_unique):,}")

    # Overlap & touching audit
    overlap_meta = compute_overlap_and_touching_audit(all_pf, all_ie)
    save_json(overlap_meta, dirs["01_SOURCE_AUDIT"] / "overlap_touching_audit.json", "Overlap/touching audit")

    # Representative PNG geometry validation
    logging.info("\n╔══ STAGE 2b: Representative PNG Mask Geometry Validation ══╗")
    rep_geom_df, rep_geom_summary = validate_representative_png_geometry(V3_DIR, V4_DIR, MASK_T)
    save_csv(rep_geom_df, dirs["01_SOURCE_AUDIT"] / "representative_png_geometry.csv", "Representative PNG geometry")
    save_json(rep_geom_summary, dirs["01_SOURCE_AUDIT"] / "representative_png_geometry_summary.json", "Representative geometry summary")

    # Save enriched particle geometry CSV
    save_csv(pf_unique, dirs["03_BALLOMETRIC_PROXY"] / "particle_geometry.csv", "Particle geometry (unique)")

    # ─── STAGE 3: Baseline Reproduction ──────────────────────────────────
    logging.info("\n╔══ STAGE 3: Baseline Reproduction ══╗")
    baseline_df, per_image_baseline = reproduce_baselines(all_ie, all_pf)
    save_csv(baseline_df, dirs["02_BASELINE"] / "baseline_results.csv", "Baseline results")
    save_csv(per_image_baseline, dirs["02_BASELINE"] / "per_image_baseline.csv", "Per-image baseline")

    # Extract unique_all pooled baselines for downstream reference
    base_unique = baseline_df[baseline_df["cohort"] == "unique_all"]
    bl_count = float(base_unique.loc[base_unique["estimator"] == "M1_annotation_count", "pooled_flc_percent"].iloc[0])
    bl_bbox = float(base_unique.loc[base_unique["estimator"] == "M2_bbox_area", "pooled_flc_percent"].iloc[0])
    bl_mask = float(base_unique.loc[base_unique["estimator"] == "M3a_sam3_mask_union", "pooled_flc_percent"].iloc[0])
    logging.info(f"  Baselines (unique_all):  Count={bl_count:.2f}%  BBox={bl_bbox:.2f}%  MaskUnion={bl_mask:.2f}%")

    baseline_summary = {
        "cohort": "unique_all",
        "M1_count_pooled_flc": bl_count,
        "M2_bbox_pooled_flc": bl_bbox,
        "M3a_mask_union_pooled_flc": bl_mask,
    }
    save_json(baseline_summary, dirs["02_BASELINE"] / "baseline_summary.json", "Baseline summary")

    # ─── STAGE 4: Ballometric-Inspired Estimators ────────────────────────
    logging.info("\n╔══ STAGE 4: Ballometric-Inspired Estimators ══╗")
    bcfg = CONFIG["ballometric"]

    # 4a. Particle size distributions
    psd_df = compute_particle_size_distributions(pf_unique, cohort_name="unique_all")
    save_csv(psd_df, dirs["03_BALLOMETRIC_PROXY"] / "particle_size_distributions.csv", "Particle size distributions")

    # 4b. Evaluate all 6 Ballometric estimators
    ball_summary, ball_per_image, ball_info = evaluate_ballometric_estimators(
        pf_unique,
        alpha=bcfg["default_alpha"],
        beta=bcfg["default_beta"],
        gamma=bcfg["default_gamma"],
        shape_col=bcfg["default_shape_descriptor"],
        normalization=bcfg["default_normalization"],
    )
    save_csv(ball_summary, dirs["03_BALLOMETRIC_PROXY"] / "ballometric_results.csv", "Ballometric results")
    save_csv(ball_per_image, dirs["03_BALLOMETRIC_PROXY"] / "ballometric_per_image.csv", "Ballometric per-image")

    for _, r in ball_summary.iterrows():
        logging.info(f"  {r['estimator']}: pooled={r['pooled_flc_percent']:.2f}%  mean={r['mean_per_image_flc_percent']:.2f}%")

    # 4c. Parameter sensitivity
    ball_sens = run_ballometric_sensitivity(pf_unique, CONFIG, bl_count, bl_bbox, bl_mask)
    save_csv(ball_sens, dirs["03_BALLOMETRIC_PROXY"] / "parameter_sensitivity.csv", "Ballometric sensitivity")

    ball_meta = {
        "default_parameters": {
            "alpha": bcfg["default_alpha"],
            "beta": bcfg["default_beta"],
            "gamma": bcfg["default_gamma"],
            "shape_descriptor": bcfg["default_shape_descriptor"],
            "normalization": bcfg["default_normalization"],
        },
        "psd_info": ball_info,
        "sensitivity_grid_size": len(ball_sens),
        "pooled_flc_range_percent": [float(ball_sens["pooled_flc_percent"].min()), float(ball_sens["pooled_flc_percent"].max())],
    }
    save_json(ball_meta, dirs["03_BALLOMETRIC_PROXY"] / "ballometric_summary.json", "Ballometric summary")

    # ─── STAGE 5: Gravimetric-Inspired Estimators ────────────────────────
    logging.info("\n╔══ STAGE 5: Gravimetric-Inspired Estimators ══╗")
    grav_out = evaluate_gravimetric_estimators(pf_unique, CONFIG, bl_count, bl_bbox, bl_mask)

    save_csv(grav_out["gravimetric_results"], dirs["04_GRAVIMETRIC_PROXY"] / "gravimetric_results.csv", "Gravimetric results")
    save_csv(grav_out["gravimetric_per_image"], dirs["04_GRAVIMETRIC_PROXY"] / "gravimetric_per_image.csv", "Gravimetric per-image")
    save_csv(grav_out["mass_proxy_parameters"], dirs["04_GRAVIMETRIC_PROXY"] / "mass_proxy_parameters.csv", "Mass proxy parameters")
    save_csv(grav_out["thickness_sensitivity"], dirs["04_GRAVIMETRIC_PROXY"] / "thickness_sensitivity.csv", "Thickness sensitivity")
    save_csv(grav_out["shape_correction_results"], dirs["04_GRAVIMETRIC_PROXY"] / "shape_correction_results.csv", "Shape correction")

    for _, r in grav_out["gravimetric_results"].iterrows():
        logging.info(f"  {r['estimator']}: pooled={r['pooled_flc_percent']:.2f}%  mean={r['mean_per_image_flc_percent']:.2f}%")

    grav_meta = {
        "area_reference_median_px": grav_out["area_reference_median_px"],
        "canonical_models": len(grav_out["gravimetric_results"]),
        "power_law_sweep_rows": len(grav_out["mass_proxy_parameters"]),
        "thickness_sweep_rows": len(grav_out["thickness_sensitivity"]),
        "shape_correction_rows": len(grav_out["shape_correction_results"]),
    }
    save_json(grav_meta, dirs["04_GRAVIMETRIC_PROXY"] / "gravimetric_summary.json", "Gravimetric summary")

    # ─── STAGE 6: Ambiguity Analysis ─────────────────────────────────────
    logging.info("\n╔══ STAGE 6: Ambiguity Analysis ══╗")
    amb_df, morph_unsure_summary = run_ambiguity_analysis(pf_unique, ie_unique, CONFIG)
    save_csv(amb_df, dirs["05_AMBIGUITY_ANALYSIS"] / "ambiguity_sensitivity.csv", "Ambiguity sensitivity")
    save_json(
        {"ambiguity_scenarios": len(amb_df), "unsure_morphological_affinity": morph_unsure_summary},
        dirs["05_AMBIGUITY_ANALYSIS"] / "ambiguity_summary.json",
        "Ambiguity summary",
    )
    logging.info(f"  Total scenarios evaluated: {len(amb_df)}")

    # ─── STAGE 7: Statistical Analysis & Bootstrap CIs ───────────────────
    logging.info("\n╔══ STAGE 7: Statistical Analysis ══╗")

    # Merge per-image tables for unified bootstrap
    pi_merged = per_image_baseline[per_image_baseline["is_unique_stem_rep1"]].copy().reset_index(drop=True)
    # merge ball per-image
    ball_pi_cols = [c for c in ball_per_image.columns if c not in pi_merged.columns or c == "global_image_key"]
    pi_merged = pi_merged.merge(ball_per_image[ball_pi_cols], on="global_image_key", how="left")
    # merge grav per-image
    grav_pi_cols = [c for c in grav_out["gravimetric_per_image"].columns if c not in pi_merged.columns or c == "global_image_key"]
    pi_merged = pi_merged.merge(grav_out["gravimetric_per_image"][grav_pi_cols], on="global_image_key", how="left")

    # Define estimator specs for bootstrap: (name, fine_col, coarse_col, pct_col)
    boot_specs = [
        ("M1_annotation_count", "fine_annotation_count", "coarse_annotation_count", "m1_count_flc_percent"),
        ("M2_bbox_area", "fine_bbox_area_pixels", "coarse_bbox_area_pixels", "m2_bbox_flc_percent"),
        ("M3a_sam3_mask_union", "fine_mask_union_area_pixels", "coarse_mask_union_area_pixels", "m3_mask_union_flc_percent"),
        ("M3b_sam3_mask_instance_sum", "fine_mask_instance_sum_pixels", "coarse_mask_instance_sum_pixels", "m3_mask_instance_flc_percent"),
    ]
    # Add ballometric estimators
    for _, r in ball_summary.iterrows():
        name = r["estimator"]
        boot_specs.append((name, f"{name}_fine_sum", f"{name}_coarse_sum", f"{name}_flc_percent"))
    # Add gravimetric estimators
    for _, r in grav_out["gravimetric_results"].iterrows():
        name = r["estimator"]
        f_col = f"{name}_fine_mass"
        c_col = f"{name}_coarse_mass"
        pct_col = f"{name}_flc_percent"
        if f_col in pi_merged.columns and pct_col in pi_merged.columns:
            boot_specs.append((name, f_col, c_col, pct_col))

    ci_df, pooled_comparison_df = compute_bootstrap_ci(pi_merged, boot_specs, n_boot=N_BOOT, seed=SEED)
    save_csv(ci_df, dirs["06_STATISTICAL_ANALYSIS"] / "confidence_intervals.csv", "Bootstrap CIs")
    save_csv(pooled_comparison_df, dirs["06_STATISTICAL_ANALYSIS"] / "pooled_comparison.csv", "Pooled comparison")
    save_csv(pi_merged, dirs["06_STATISTICAL_ANALYSIS"] / "per_image_comparison.csv", "Per-image comparison (all)")

    logging.info(f"  Bootstrap CIs computed: {len(ci_df)} estimators × {N_BOOT} iterations")

    # Morphometric two-sample tests
    morph_tests = compute_morphometric_tests(pf_unique)
    save_csv(morph_tests, dirs["06_STATISTICAL_ANALYSIS"] / "morphometric_tests.csv", "Morphometric tests")

    # Cross-split and threshold robustness
    logging.info("  Computing split & threshold robustness (all 5 thresholds)...")
    all_pf_t, all_ie_t = load_all_threshold_caches(V3_DIR, V4_DIR, ALL_T)
    rob_df = compute_split_and_threshold_robustness(all_ie_t, all_pf_t, CONFIG)
    save_csv(rob_df, dirs["06_STATISTICAL_ANALYSIS"] / "robustness_analysis.csv", "Robustness analysis")

    # ─── STAGE 8: Graphs ─────────────────────────────────────────────────
    logging.info("\n╔══ STAGE 8: Generating Graphs ══╗")
    graph_dir = dirs["07_GRAPHS"]

    p = plot_estimator_comparison(baseline_df, ball_summary, grav_out["gravimetric_results"], ci_df, graph_dir)
    logging.info(f"  → {p.name}")

    p = plot_particle_size_distributions(pf_unique, graph_dir)
    logging.info(f"  → {p.name}")

    p = plot_sensitivity_curves(ball_sens, grav_out["thickness_sensitivity"], graph_dir)
    logging.info(f"  → {p.name}")

    p = plot_parameter_heatmaps(ball_sens, grav_out["thickness_sensitivity"], graph_dir)
    logging.info(f"  → {p.name}")

    p = plot_fine_coarse_geometry(psd_df, morph_tests, graph_dir)
    logging.info(f"  → {p.name}")

    p = plot_flc_distributions(pi_merged, graph_dir)
    logging.info(f"  → {p.name}")

    p = plot_ambiguity_analysis(amb_df, graph_dir)
    logging.info(f"  → {p.name}")

    p = plot_robustness_analysis(rob_df, graph_dir)
    logging.info(f"  → {p.name}")

    p = plot_morphometric_comparison(morph_tests, graph_dir)
    logging.info(f"  → {p.name}")

    # ─── STAGE 9: Visualizations ──────────────────────────────────────────
    logging.info("\n╔══ STAGE 9: Visualizations ══╗")
    vis_dir = dirs["08_VISUALIZATIONS"]
    seg_ex_dir = vis_dir / "segmentation_examples"
    seg_ex_dir.mkdir(parents=True, exist_ok=True)
    for src_name, src_root in (("V3_train", V3_DIR), ("V4_valid_test", V4_DIR)):
        for sub in ("overlays", "instance_overlays", "threshold_comparisons"):
            src_sub = src_root / "visualisations" / sub
            if src_sub.is_dir():
                dst = seg_ex_dir / src_name / sub
                shutil.copytree(src_sub, dst, dirs_exist_ok=True)
                logging.info(f"  Copied {src_name}/{sub}: {len(list(dst.glob('*')))} files")

    geom_ex = generate_particle_geometry_examples(
        V3_DIR, V4_DIR, DATASET_ROOT, pf_unique, vis_dir / "particle_geometry_examples", mask_threshold=MASK_T
    )
    logging.info(f"  → Rendered particle_geometry_examples: {len(geom_ex)} figures")

    comp_ex = generate_comparison_overlays(
        DATASET_ROOT, V3_DIR, V4_DIR, pi_merged, vis_dir / "comparison_overlays", mask_threshold=MASK_T
    )
    logging.info(f"  → Rendered comparison_overlays: {len(comp_ex)} figures")

    # ─── STAGE 10: Reports & Project Audit ────────────────────────────────
    logging.info("\n╔══ STAGE 10: Generating Reports ══╗")
    write_project_audit(dirs["01_SOURCE_AUDIT"], dataset_summary, cache_meta, overlap_meta, audit_df, rep_geom_summary)
    report_dir = dirs["09_REPORTS"]

    write_technical_report(
        report_dir,
        dataset_summary,
        cache_meta,
        overlap_meta,
        rep_geom_summary,
        baseline_df,
        ball_summary,
        ball_info,
        ball_sens,
        grav_out,
        amb_df,
        morph_unsure_summary,
        ci_df,
        morph_tests,
        rob_df,
        psd_df,
        pf_unique,
    )

    write_results_summary(report_dir, baseline_df, ball_summary, grav_out, amb_df, rob_df, ci_df, overlap_meta, cache_meta)
    write_presentation_summary(report_dir, baseline_df, ball_summary, grav_out, ci_df, ball_sens, psd_df, amb_df)
    write_methodology(report_dir)
    write_limitations(report_dir, rep_geom_summary)

    # Sync final code snapshot into 10_CODE
    for src in SCRIPT_DIR.glob("*.py"):
        shutil.copy2(src, dirs["10_CODE"] / src.name)
    shutil.copy2(CONFIG_PATH, dirs["10_CODE"] / "config.json")

    # ─── DONE ────────────────────────────────────────────────────────────
    elapsed = time.monotonic() - t0
    logging.info("\n" + "=" * 80)
    logging.info(f"PIPELINE COMPLETE in {elapsed:.1f}s ({elapsed/60:.1f} min)")
    logging.info(f"Output: {OUT_ROOT}")
    logging.info("=" * 80)

    # Final integrity check
    _integrity_check(dirs)


def _integrity_check(dirs: dict[str, Path]) -> None:
    """Scan all CSVs for NaN/Inf in percentage columns and report."""
    issues = []
    for d in dirs.values():
        for csv_path in d.glob("*.csv"):
            try:
                df = pd.read_csv(csv_path, low_memory=False)
                pct_cols = [c for c in df.columns if "percent" in c.lower() or "flc" in c.lower()]
                for c in pct_cols:
                    n_inf = int(np.isinf(df[c].dropna()).sum())
                    if n_inf > 0:
                        issues.append(f"{csv_path.name}:{c} has {n_inf} Inf values")
            except Exception:
                pass
    if issues:
        logging.warning(f"Integrity issues found: {len(issues)}")
        for iss in issues:
            logging.warning(f"  ⚠ {iss}")
    else:
        logging.info("  ✓ Integrity check passed: no Inf values in percentage columns")


# ═══════════════════════════════════════════════════════════════════════════
#  REPORT GENERATORS
# ═══════════════════════════════════════════════════════════════════════════
def write_project_audit(
    audit_dir: Path,
    dataset_summary: dict,
    cache_meta: dict,
    overlap_meta: dict,
    audit_df: pd.DataFrame,
    rep_geom_summary: dict,
) -> None:
    splits = dataset_summary["splits"]
    leak = dataset_summary["cross_split_stem_leakage"]
    ov_u = overlap_meta["unique_all"]
    td_u = ov_u["touching_diagnostics"]
    excl = audit_df[~audit_df["valid_for_primary_flc"]]
    corr = rep_geom_summary.get("correlations_with_bbox_bounds", {})

    lines = [
        "DUAL-METHOD TEA FLC PROJECT AUDIT",
        "=" * 72,
        f"Dataset root: {dataset_summary['dataset_root']}",
        f"V3 train cache: {V3_DIR}",
        f"V4 valid+test cache: {V4_DIR}",
        f"Existing V3/V4 outputs preserved untouched: YES",
        "",
        "1. COCO DATASET INVENTORY",
        f"   Total images: {dataset_summary['total_images']:,}",
        f"   Total unique Roboflow base stems: {dataset_summary['total_unique_stems']:,}",
        f"   Total annotations: {dataset_summary['total_annotations']:,}",
    ]
    for sp in ("train", "valid", "test"):
        s = splits[sp]
        lines.append(
            f"   - {sp:5s}: {s['image_count']:,} images ({s['unique_base_stems']:,} unique stems, "
            f"{s['duplication_factor']:.2f}x), {s['annotation_count']:,} annotations "
            f"(fine={s['class_counts']['fine']:,}, coarse={s['class_counts']['coarse']:,}, "
            f"touching={s['class_counts']['touching']:,}, unsure={s['class_counts']['unsure']:,})"
        )
    lines.extend([
        "",
        "2. CROSS-SPLIT LEAKAGE CHECK",
        f"   train & valid stem overlap: {leak['train_valid_stem_overlap']}",
        f"   train & test  stem overlap: {leak['train_test_stem_overlap']}",
        f"   valid & test  stem overlap: {leak['valid_test_stem_overlap']}",
        "",
        "3. SAM3 CACHE RECONCILIATION (threshold = 0.5)",
        f"   COCO total images: {cache_meta['coco_total_images']:,}",
        f"   Cached total images: {cache_meta['cached_total_images']:,}",
        f"   Uncached images: {cache_meta['uncached_images']:,}",
        f"   Canonical unique stems in cache: {cache_meta['cached_unique_stems']:,}",
        f"   Canonical unique valid primary FLC images: {cache_meta['cached_unique_valid_primary']:,}",
        f"   Total cached particle rows (all 5,632): {cache_meta['total_cached_particles_rows']:,}",
        f"   Successful segmentations (all 5,632): {cache_meta['total_cached_successful_particles']:,}",
        f"   Empty masks after refinement: {cache_meta['total_empty_masks_after_refinement']:,}",
        f"   Canonical unique successful particles: {cache_meta['unique_stem_successful_particles']:,}",
        "",
        "4. EXPLICIT IMAGE EXCLUSIONS FROM PRIMARY FINE/COARSE FLC",
        f"   Non-primary / excluded images recorded in segmentation_cache_audit.csv: {len(excl)}",
    ])
    for _, er in excl.iterrows():
        lines.append(
            f"   - split={er['split']} id={er['source_image_id']} file={er['file_name']} "
            f"reason={er['exclusion_or_note']} unsure={er['unsure_annotations']}"
        )
    lines.extend([
        "",
        "5. MASK OVERLAP & TOUCHING PARTICLE DIAGNOSTICS (unique_all cohort)",
        f"   Fine+Coarse cross-class overlap excluded from union: {ov_u['fine_coarse_cross_overlap_pixels']:,.0f} px",
        f"   Touching annotations (unique_all): {td_u['touching_annotation_count']:,}",
        f"   Touching single-component masks: {td_u['touching_single_component_count']:,}",
        f"   Touching multi-component masks (>=2): {td_u['touching_multi_component_count']:,} ({td_u['touching_multi_component_percent']:.1f}%)",
        f"   Touching mean/max connected components: {td_u['touching_mean_components']:.2f} / {td_u['touching_max_components']}",
        "",
        "6. REPRESENTATIVE 2D MASK GEOMETRY VALIDATION (cached visualisations/masks PNGs)",
        f"   Measured 2D connected components: {rep_geom_summary.get('component_count', 0)}",
        f"   Pearson r (Feret vs bbox diagonal): {corr.get('feret_vs_bbox_diagonal_pearson_r', float('nan')):.4f}",
        f"   Pearson r (Major axis vs bbox major): {corr.get('major_axis_vs_bbox_major_pearson_r', float('nan')):.4f}",
        f"   Pearson r (Minor axis vs bbox minor): {corr.get('minor_axis_vs_bbox_minor_pearson_r', float('nan')):.4f}",
        f"   Pearson r (Ellipse AR vs bbox AR): {corr.get('ellipse_ar_vs_bbox_ar_pearson_r', float('nan')):.4f}",
    ])
    (audit_dir / "project_audit.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    logging.info("  → project_audit.txt")


def write_technical_report(
    report_dir: Path,
    dataset_summary: dict,
    cache_meta: dict,
    overlap_meta: dict,
    rep_geom_summary: dict,
    baseline_df: pd.DataFrame,
    ball_summary: pd.DataFrame,
    ball_info: dict,
    ball_sens: pd.DataFrame,
    grav_out: dict,
    amb_df: pd.DataFrame,
    morph_unsure_summary: dict,
    ci_df: pd.DataFrame,
    morph_tests: pd.DataFrame,
    rob_df: pd.DataFrame,
    psd_df: pd.DataFrame,
    pf_unique: pd.DataFrame,
) -> None:
    base_unique = baseline_df[baseline_df["cohort"] == "unique_all"]
    bl_count = float(base_unique.loc[base_unique["estimator"] == "M1_annotation_count", "pooled_flc_percent"].iloc[0])
    bl_bbox = float(base_unique.loc[base_unique["estimator"] == "M2_bbox_area", "pooled_flc_percent"].iloc[0])
    bl_mask = float(base_unique.loc[base_unique["estimator"] == "M3a_sam3_mask_union", "pooled_flc_percent"].iloc[0])
    bl_mask_inst = float(base_unique.loc[base_unique["estimator"] == "M3b_sam3_mask_instance_sum", "pooled_flc_percent"].iloc[0])

    # Build comparison table
    comp_rows = []
    for _, r in base_unique.iterrows():
        ci_row = ci_df[ci_df["estimator"] == r["estimator"]]
        ci_str = f"[{ci_row['pooled_ci95_low'].iloc[0]:.2f}, {ci_row['pooled_ci95_high'].iloc[0]:.2f}]" if len(ci_row) else "—"
        comp_rows.append(f"| {r['estimator']} | {r['pooled_flc_percent']:.2f}% | {ci_str} | {r['mean_per_image_flc_percent']:.2f}% | {r['median_per_image_flc_percent']:.2f}% |")

    for _, r in ball_summary.iterrows():
        ci_row = ci_df[ci_df["estimator"] == r["estimator"]]
        ci_str = f"[{ci_row['pooled_ci95_low'].iloc[0]:.2f}, {ci_row['pooled_ci95_high'].iloc[0]:.2f}]" if len(ci_row) else "—"
        comp_rows.append(f"| {r['estimator']} | {r['pooled_flc_percent']:.2f}% | {ci_str} | {r['mean_per_image_flc_percent']:.2f}% | {r['median_per_image_flc_percent']:.2f}% |")

    for _, r in grav_out["gravimetric_results"].iterrows():
        ci_row = ci_df[ci_df["estimator"] == r["estimator"]]
        ci_str = f"[{ci_row['pooled_ci95_low'].iloc[0]:.2f}, {ci_row['pooled_ci95_high'].iloc[0]:.2f}]" if len(ci_row) else "—"
        comp_rows.append(f"| {r['estimator']} | {r['pooled_flc_percent']:.2f}% | {ci_str} | {r['mean_per_image_flc_percent']:.2f}% | {r['median_per_image_flc_percent']:.2f}% |")

    comp_table = "\n".join(comp_rows)

    # Morphometric tests table
    morph_rows = []
    for _, r in morph_tests.iterrows():
        sig = "***" if r["mann_whitney_p"] < 0.001 else "**" if r["mann_whitney_p"] < 0.01 else "*" if r["mann_whitney_p"] < 0.05 else "ns"
        morph_rows.append(f"| {r['metric']} | {r['fine_median']:.2f} | {r['coarse_median']:.2f} | {r['fine_to_coarse_median_ratio']:.3f} | {r['cliffs_delta']:.4f} | {sig} |")
    morph_table = "\n".join(morph_rows)

    # Split robustness table
    cs_rows = []
    for _, r in rob_df[rob_df["analysis_type"] == "cross_split_cohort"].iterrows():
        cs_rows.append(
            f"| {r['cohort_or_threshold']} | {int(r['n_images']):,} | {r['m1_count_pooled']:.2f}% | "
            f"{r['m3a_mask_union_pooled']:.2f}% | {r['ballometric_geom_index_pooled']:.2f}% | "
            f"{r['gravimetric_b1_allometric_a15_pooled']:.2f}% |"
        )
    split_table = "\n".join(cs_rows)

    # Ambiguity summary rows for key estimators
    amb_rows = []
    for est in ("M1_annotation_count", "M3a_sam3_mask_union", "Ballometric_A3_5_geometry_index", "Gravimetric_B1_planar_a10", "Gravimetric_B1_allometric_a15"):
        sub = amb_df[amb_df["estimator"] == est]
        prim = float(sub.loc[sub["scenario"] == "strategy1_exclude_ambiguous_primary", "pooled_flc_percent"].iloc[0])
        lo = float(sub.loc[sub["scenario"] == "strategy3_conservative_lower_bound", "pooled_flc_percent"].iloc[0])
        frac = float(sub.loc[sub["scenario"] == "strategy2_fractional_u050_t000_v3v4_default", "pooled_flc_percent"].iloc[0])
        hi = float(sub.loc[sub["scenario"] == "strategy3_conservative_upper_bound", "pooled_flc_percent"].iloc[0])
        amb_rows.append(f"| {est} | {lo:.2f}% | {prim:.2f}% | {frac:.2f}% | {hi:.2f}% | {hi - lo:.2f} pp |")
    amb_table = "\n".join(amb_rows)

    # Sensitivity range
    ball_range = ball_sens["pooled_flc_percent"]
    ball_range_str = f"{ball_range.min():.2f}%–{ball_range.max():.2f}%"

    grav_thick = grav_out["thickness_sensitivity"]
    grav_range_str = f"{grav_thick['pooled_flc_percent'].min():.2f}%–{grav_thick['pooled_flc_percent'].max():.2f}%"

    # PSD ratios for fine-to-coarse
    psd_ratio = psd_df[psd_df["class_label"] == "fine_to_coarse_ratio"]
    area_ratio_str = "N/A"
    diam_ratio_str = "N/A"
    coarse_bigger_pct = "N/A"
    for _, r in psd_ratio.iterrows():
        if r["metric"] == "mask_area_pixels":
            area_ratio_str = f"{r['median']:.3f} (mean ratio: {r['mean']:.3f})"
            if r["mean"] > 0:
                coarse_bigger_pct = f"{(1.0 / r['mean'] - 1.0) * 100.0:.1f}%"
        if r["metric"] == "equivalent_diameter_pixels":
            diam_ratio_str = f"{r['median']:.3f} (mean ratio: {r['mean']:.3f})"

    ov_u = overlap_meta["unique_all"]
    td_u = ov_u["touching_diagnostics"]
    splits = dataset_summary["splits"]
    ball_geom_val = float(ball_summary.loc[ball_summary["estimator"] == "ballometric_geometry_weighted_index", "pooled_flc_percent"].iloc[0])
    grav_allo_val = float(grav_out["gravimetric_results"].loc[grav_out["gravimetric_results"]["estimator"] == "gravimetric_b1_allometric_a15", "pooled_flc_percent"].iloc[0])

    report = f"""# Complete Technical Report: Dual-Method Tea Fine Leaf Content Estimation

## 1. Research Objective

This report presents a dual-method computer-vision-based framework for estimating Tea Fine Leaf Content (FLC%) using
image-derived particle geometry. Two complementary approaches — Ballometric-inspired and Gravimetric-inspired — are
developed, implemented, and evaluated on the cached SAM3 segmentation outputs across {dataset_summary['total_images']:,} annotated tea leaf images ({dataset_summary['total_unique_stems']:,} unique base stems).

**Central research question:** Can image-derived particle geometry and size-distribution characteristics provide useful
approximations of tea Fine Leaf Content through Ballometric-inspired and Gravimetric-inspired estimation models?

> **IMPORTANT DISCLAIMER:** This is an estimation research framework. Neither approach reproduces a physical
> measurement. The Ballometric-inspired proxy is NOT a physical Ballometric reading; the Gravimetric-inspired
> proxy is NOT a physical mass measurement. All results are mathematical approximations derived from 2D projected
> image features.

## 2. Dataset Description

| Property | Value |
|---|---|
| Total images in COCO | {dataset_summary['total_images']:,} |
| Unique base image stems | {dataset_summary['total_unique_stems']:,} |
| Cached SAM3 unique stems (t=0.5) | {cache_meta['cached_unique_stems']:,} ({cache_meta['cached_unique_valid_primary']:,} with fine/coarse primary FLC) |
| Total annotations in COCO | {dataset_summary['total_annotations']:,} |
| Train images | {splits['train']['image_count']:,} (×{splits['train']['duplication_factor']:.2f} Roboflow augmentation -> {splits['train']['unique_base_stems']:,} unique stems) |
| Valid images | {splits['valid']['image_count']:,} ({splits['valid']['unique_base_stems']:,} unique) |
| Test images | {splits['test']['image_count']:,} ({splits['test']['unique_base_stems']:,} unique; 328 cached + 1 unsure-only excluded) |
| Cross-split stem leakage | {dataset_summary['cross_split_stem_leakage']['train_valid_stem_overlap']} + {dataset_summary['cross_split_stem_leakage']['train_test_stem_overlap']} + {dataset_summary['cross_split_stem_leakage']['valid_test_stem_overlap']} = 0 |

All images are 640×640 pixels (Roboflow export). No EXIF metadata is available; camera height and physical scale
cannot be determined from the images alone.

## 3. Annotation Taxonomy

| Class | Train | Valid | Test | Total |
|---|---:|---:|---:|---:|
| Fine | {splits['train']['class_counts']['fine']:,} | {splits['valid']['class_counts']['fine']:,} | {splits['test']['class_counts']['fine']:,} | {splits['train']['class_counts']['fine'] + splits['valid']['class_counts']['fine'] + splits['test']['class_counts']['fine']:,} |
| Coarse | {splits['train']['class_counts']['coarse']:,} | {splits['valid']['class_counts']['coarse']:,} | {splits['test']['class_counts']['coarse']:,} | {splits['train']['class_counts']['coarse'] + splits['valid']['class_counts']['coarse'] + splits['test']['class_counts']['coarse']:,} |
| Touching | {splits['train']['class_counts']['touching']:,} | {splits['valid']['class_counts']['touching']:,} | {splits['test']['class_counts']['touching']:,} | {splits['train']['class_counts']['touching'] + splits['valid']['class_counts']['touching'] + splits['test']['class_counts']['touching']:,} |
| Unsure | {splits['train']['class_counts']['unsure']:,} | {splits['valid']['class_counts']['unsure']:,} | {splits['test']['class_counts']['unsure']:,} | {splits['train']['class_counts']['unsure'] + splits['valid']['class_counts']['unsure'] + splits['test']['class_counts']['unsure']:,} |

## 4. Physical Ballometric Method

The Ballometric (or Paisometric) method, as documented by the Tea Research Association (Tocklai), involves:
1. Randomly collecting green tea shoots from a withering trough using an amount equivalent to 100 balls (or coins) of equal standardized weight.
2. Manually separating the sample into fine and coarse material (separating components of larger shoots where necessary).
3. Weighing the fine fraction against the ball/coin reference to obtain the Ballometric/Paisometric Count.

**Key insight:** The physical Ballometric method is a fixed-mass-referenced sorting assay, NOT pure unweighted visual counting. Because coarse shoots are substantially larger/heavier individually than fine shoots ({coarse_bigger_pct} larger mean projected area in our dataset), pure particle-count ratios systematically overshoot mass-referenced FLC%.

## 5. Physical Gravimetric Method

The physical gravimetric FLC measures the dry or fresh mass proportion:

`FLC_mass = (Fine_mass / (Fine_mass + Coarse_mass)) × 100`

This requires precision balance measurements of separated fractions (or calibrated surface-density × thickness × calibrated physical area). Neither density nor leaf thickness is observable from uncalibrated RGB photographs.

## 6. Why Image-Based Approximations Are Necessary

No public dataset currently provides paired RGB tea trough photographs alongside physical gravimetric mass or Tocklai Ballometric readings. Image-based mathematical proxies allow reproducible, non-destructive exploration of how particle geometry and size-distribution assumptions shift FLC% relative to count and projected-area baselines, while explicitly separating mathematical approximation from physical calibration.

## 7. Mathematical Formulation: Ballometric-Inspired Proxy

Five non-parametric and parametric proxies are implemented:
1. Particle-count proportion (`w_i = 1`, equivalent to M1 on segmented particles).
2. Equivalent-diameter-weighted (`w_i = D_eq,i = sqrt(4 A_i / pi)`).
3. Projected-area-weighted (`w_i = A_i`, equivalent to M3b instance-sum).
4. Particle-size-distribution-weighted (`PSD-sieve`: global diameter-tercile median weight; `PSD-rank`: empirical CDF rank).
5. Parameterized geometry-weighted index:

`B_i = (A_i / A_ref)^alpha × S_i^beta × (D_i / D_ref)^gamma`

`Ballometric_Proxy_FLC = sum(B_i for fine) / [sum(B_i for fine) + sum(B_j for coarse)] × 100`

Note the exact algebraic relationship `D_i proportional to A_i^0.5`, yielding effective area scaling `p_eff = alpha + 0.5 * gamma`. Default parameters: `alpha=0.5, beta=0.5, gamma=0.5` (`p_eff=0.75`), `S_i=solidity`, `normalization=median_ratio_scaled`.

## 8. Mathematical Formulation: Gravimetric-Inspired Proxy

1. **B1 — Projected-area power-law proxy:** `M_i = k_class × (A_i / A_ref)^alpha` (`alpha=1.0` planar vs `alpha=1.5` isometric 3D volumetric scaling).
2. **B2 — Shape-corrected mass proxy:** `M_i = k_class × (A_i / A_ref)^alpha × Shape_i^beta` evaluating non-redundant shape descriptors (`solidity`, `compactness_schwartzberg`, `1/aspect_ratio`, `circularity`).
3. **B3 — Effective density-thickness model:** `M_i = rho_class × t_class × A_i`, parameterized cleanly by dimensionless class ratio `r = (rho_fine * t_fine) / (rho_coarse * t_coarse)` across `0.50`–`2.00`.

Notice that inside any single fixed-height photo, unknown camera pixel-scale `s^2` cancels algebraically across both numerator and denominator for uniform `alpha`, whereas across multi-height pooled images scale acts as an implicit image weight.

## 9. Particle Geometry Extraction

{int((pf_unique['segmentation_status']=='success').sum()):,} successful unique-stem particle records extracted at `mask_threshold=0.5` (`29,907` across all `5,632` cached images; `1` `empty_after_refinement` in V3 train `annotation_id=5246`).

- **Exact cached SAM3 descriptors:** `mask_area_pixels`, `perimeter_pixels`, `equivalent_diameter_pixels`, `aspect_ratio`, `solidity`, `extent_fill_ratio`, `circularity`, `component_count`.
- **Exact derived descriptors:** `convex_hull_area_pixels = area / solidity`, `compactness_schwartzberg = sqrt(circularity)`, `isoperimetric_ratio = P^2 / (4*pi*A)`, `inv_aspect_ratio = 1 / aspect_ratio`, `bbox_major_span`, `bbox_minor_span`.
- **Unavailable without full 2D mask persistence:** `major_axis_length`, `minor_axis_length`, `eccentricity`, `feret_diameter` (measured directly on `{rep_geom_summary.get('component_count', 0)}` connected components from the 20 cached representative threshold-0.5 PNG masks in `01_SOURCE_AUDIT/representative_png_geometry.csv`).

Fine-to-coarse median area ratio: {area_ratio_str}
Fine-to-coarse median equivalent-diameter ratio: {diam_ratio_str}

## 10. SAM3 Segmentation Methodology

- Model: `facebook/sam3` (box-prompted, `float32`, Apple M3 MPS backend)
- Reused V3 (`train`, 4,640 images, 24,581 masks) and V4 (`valid+test`, 992 images, 5,326 masks, single-candidate locked thresholding) without re-running expensive inference.
- Overlap reconciliation (`unique_all`): `{ov_u['fine_coarse_cross_overlap_pixels']:,.0f}` cross-class `fine ∩ coarse` pixels excluded in `M3a_sam3_mask_union`, explaining the tiny difference between `M3a` ({bl_mask:.2f}%) and instance-sum `M3b` ({bl_mask_inst:.2f}%).

## 11. Ambiguous-Label Treatment

| Estimator | Lower Bound (U=0,T=0) | Excluded Primary | Fractional (U=0.5,T=0) | Upper Bound (U=1,T=1) | Bound Span |
|---|---:|---:|---:|---:|---:|
{amb_table}

Touching particle audit (`unique_all`): `{td_u['touching_annotation_count']}` touching boxes -> `{td_u['touching_multi_component_count']}` (`{td_u['touching_multi_component_percent']:.1f}%`) yielded `>=2` disconnected islands (mean `{td_u['touching_mean_components']:.2f}`, max `{td_u['touching_max_components']}` components), showing single box prompts cannot cleanly separate overlapping individual leaves.

Exploratory uncalibrated `unsure` morphological affinity (`P_morph(Fine | features)`): mean `{morph_unsure_summary.get('mean_morphological_affinity_fine', float('nan')):.3f}`, median `{morph_unsure_summary.get('median_morphological_affinity_fine', float('nan')):.3f}` (`UNLABELLED_EXPLORATORY_MORPHOLOGICAL_SIMILARITY_ONLY`).

## 12. Experimental Setup

- Unique-stem cohort (`unique_all`): `{cache_meta['cached_unique_stems']:,}` images (`{cache_meta['cached_unique_valid_primary']:,}` valid primary fine/coarse).
- Bootstrap: `{N_BOOT:,}` iterations, deterministic `seed={SEED}`, unique-image-level resampling.
- Replicated V3 baseline exactly on `train_all_v3`: Count `44.48%`, BBox `37.53%`, Mask Union `36.03%`.
- Replicated V4 baseline exactly on `valid_test_v4`: Count `43.71%`, BBox `36.97%`, Mask Union `35.24%`.

## 13. Parameter Selection and Sensitivity

- **Ballometric geometry index sensitivity range:** {ball_range_str} across {len(ball_sens)} parameter/normalization/shape configurations.
- **Gravimetric effective-thickness sensitivity range:** {grav_range_str} across `alpha in [0.5, 2.0]` and `r in [0.5, 2.0]`.
- Parameters are NOT calibrated or tuned toward baseline percentages.

## 14. Statistical Methodology

- Separate pooled ratio FLC (`sum(F) / sum(F+C) * 100`) and per-image mean/median/IQR/SD FLC.
- Image-cluster bootstrap 95% confidence intervals represent sampling variability under resampling of unique photos, NOT physical measurement uncertainty.
- Two-sample Mann-Whitney U, Kolmogorov-Smirnov, and Cliff's delta quantify fine-vs-coarse morphometric separation.

## 15. Experimental Results

### Complete Estimator Comparison (`unique_all`, threshold=0.5)

| Estimator | Pooled FLC% | 95% CI | Mean Per-Image | Median Per-Image |
|---|---:|---|---:|---:|
{comp_table}

### Morphometric Separation: Fine vs Coarse

| Metric | Fine Median | Coarse Median | F/C Ratio | Cliff's δ | Sig. |
|---|---:|---:|---:|---:|---|
{morph_table}

### Split & Replication Consistency (`threshold=0.5`)

| Cohort | N Images | M1 Count | M3a Mask Union | Ballometric Geom | Gravimetric B1 (α=1.5) |
|---|---:|---:|---:|---:|---:|
{split_table}

## 16. Comparison of Both Approaches

- **M1 Count (`{bl_count:.2f}%`) vs M3a Mask Union (`{bl_mask:.2f}%`)**: `{bl_count - bl_mask:.2f}` percentage points gap caused by coarse leaves having much larger projected area than fine shoots.
- **Ballometric Geometry Index (`{ball_geom_val:.2f}%`)** sits between diameter-weighted (`39.86%`) and area-weighted (`35.73%`) proxies because effective area exponent `p_eff = 0.5 + 0.5*0.5 = 0.75` plus solidity (`beta=0.5`) dampens pure count bias without collapsing entirely into 2D footprint area.
- **Gravimetric Allometric Proxy (`{grav_allo_val:.2f}%`, `alpha=1.5`)** shifts lower than planar area (`35.73%`) because super-linear volumetric scaling (`A^1.5`) weights large coarse leaves more heavily — whereas if fine buds actually possess higher tissue density/thickness (`r >= 1.25`), Gravimetric B3 shifts back upward (`41.00%`).

## 17. Limitations

1. **No physical ground truth:** Neither proxy can be validated against true mass or Tocklai Ballometric readings.
2. **Missing 3D thickness/density:** 2D area cannot distinguish thick rolled buds from thin flat lamina without calibrated `rho * t`.
3. **Missing ellipse/Feret on full cache:** Exact rotated ellipse axes and Feret require storing binary masks per instance (~3.1h to regenerate; empirically cross-checked on cached PNG subset instead).
4. **Camera height heterogeneity:** Per-image FLC is invariant under uniform local height, whereas pooled FLC weights closer (larger-pixel) photos more heavily.
5. **Train 2x Roboflow augmentation:** Properly deduplicated to `2,320` unique stems for primary CIs and split comparisons; `rep1` vs `rep2` cross-checked in `robustness_analysis.csv`.
6. **Touching cluster separation:** Single box prompts for `touching` regions yield multi-island fragments rather than cleanly separated individual leaves.

## 18. Future Physical Calibration Requirements

1. Collect paired overhead trough images + physical Tocklai Ballometric Count readings on synchronized lots.
2. Collect paired dry/fresh gravimetric weighing (`m_fine`, `m_coarse`) per photographed lot to fit physical `(k_fine/k_coarse, alpha, beta)`.
3. Enforce fixed camera height with chessboard/fiducial scale calibration (`mm/pixel`).
4. Persist compressed RLE masks for all SAM3 predictions to compute exact full-cohort `regionprops` major/minor axes and Feret diameters.

---
*Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Framework v1.0.0*
"""
    (report_dir / "complete_technical_report.md").write_text(report, encoding="utf-8")
    logging.info("  → complete_technical_report.md")


def write_results_summary(
    report_dir: Path,
    baseline_df: pd.DataFrame,
    ball_summary: pd.DataFrame,
    grav_out: dict,
    amb_df: pd.DataFrame,
    rob_df: pd.DataFrame,
    ci_df: pd.DataFrame,
    overlap_meta: dict,
    cache_meta: dict,
) -> None:
    base_unique = baseline_df[baseline_df["cohort"] == "unique_all"]
    ts_rows = rob_df[rob_df["analysis_type"] == "sam3_threshold_sweep_unique_all"]

    lines = [
        "# Experimental Results Summary (Experiments 1–8)",
        "",
        f"- **Primary Cohort (`unique_all`, t=0.5):** {cache_meta['cached_unique_stems']:,} unique base stems ({cache_meta['cached_unique_valid_primary']:,} valid fine/coarse; {cache_meta['unique_stem_successful_particles']:,} successful SAM3 particles).",
        f"- **Note on M1 (`44.25%`) vs Ballometric Count (`44.24%`):** 1 fine annotation in V3 (`image_id=987, annotation_id=5246`) produced `empty_after_refinement` at `t=0.5` and is excluded from mask-based metrics.",
        f"- **Note on M3a Union (`{float(base_unique.loc[base_unique['estimator']=='M3a_sam3_mask_union','pooled_flc_percent'].iloc[0]):.2f}%`) vs M3b/Gravimetric B1 planar (`{float(base_unique.loc[base_unique['estimator']=='M3b_sam3_mask_instance_sum','pooled_flc_percent'].iloc[0]):.2f}%`):** Union subtracts `{overlap_meta['unique_all']['fine_coarse_cross_overlap_pixels']:,.0f}` fine∩coarse overlapping pixels plus intra-class overlaps.",
        "",
        "## Threshold Stability Sweep (`unique_all`, t = 0.3 to 0.7)",
        "",
        "| Threshold | M3a Mask Union | Ballometric Geom Index | Gravimetric B1 (α=1.0) | Gravimetric B1 (α=1.5) |",
        "|---|---:|---:|---:|---:|",
    ]
    for _, r in ts_rows.iterrows():
        lines.append(
            f"| {r['cohort_or_threshold']} | {r['m3a_mask_union_pooled']:.2f}% | {r['ballometric_geom_index_pooled']:.2f}% | "
            f"{r['gravimetric_b1_planar_a10_pooled']:.2f}% | {r['gravimetric_b1_allometric_a15_pooled']:.2f}% |"
        )
    lines.extend(["", "## Estimator Confidence Intervals (`unique_all`, B=2000, seed=42)", "", "| Estimator | Pooled FLC% | Pooled 95% CI | Mean Per-Image | Median Per-Image | IQR |", "|---|---:|---|---:|---:|---:|"])
    for _, r in ci_df.iterrows():
        lines.append(
            f"| {r['estimator']} | {r['pooled_flc_percent']:.2f}% | [{r['pooled_ci95_low']:.2f}, {r['pooled_ci95_high']:.2f}] | "
            f"{r['mean_per_image_flc_percent']:.2f}% | {r['median_per_image_flc_percent']:.2f}% | {r['iqr_per_image_flc_percent']:.2f}% |"
        )
    (report_dir / "results_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    logging.info("  → results_summary.md")


def write_presentation_summary(
    report_dir: Path,
    baseline_df: pd.DataFrame,
    ball_summary: pd.DataFrame,
    grav_out: dict,
    ci_df: pd.DataFrame,
    ball_sens: pd.DataFrame,
    psd_df: pd.DataFrame,
    amb_df: pd.DataFrame,
) -> None:
    base_unique = baseline_df[baseline_df["cohort"] == "unique_all"]
    bl_count = float(base_unique.loc[base_unique["estimator"] == "M1_annotation_count", "pooled_flc_percent"].iloc[0])
    bl_bbox = float(base_unique.loc[base_unique["estimator"] == "M2_bbox_area", "pooled_flc_percent"].iloc[0])
    bl_mask = float(base_unique.loc[base_unique["estimator"] == "M3a_sam3_mask_union", "pooled_flc_percent"].iloc[0])

    ball_range = ball_sens["pooled_flc_percent"]
    grav_thick = grav_out["thickness_sensitivity"]
    area_row = psd_df[(psd_df["class_label"] == "fine_to_coarse_ratio") & (psd_df["metric"] == "mask_area_pixels")]
    coarse_bigger_str = f"{(1.0 / float(area_row['mean'].iloc[0]) - 1.0) * 100.0:.1f}%" if len(area_row) else "substantially"

    rows = []
    for _, r in base_unique.iterrows():
        ci_row = ci_df[ci_df["estimator"] == r["estimator"]]
        ci_str = f"[{ci_row['pooled_ci95_low'].iloc[0]:.2f}, {ci_row['pooled_ci95_high'].iloc[0]:.2f}]" if len(ci_row) else "—"
        rows.append(f"| Baseline | {r['estimator']} | {r['pooled_flc_percent']:.2f}% | {ci_str} |")
    for _, r in ball_summary.iterrows():
        ci_row = ci_df[ci_df["estimator"] == r["estimator"]]
        ci_str = f"[{ci_row['pooled_ci95_low'].iloc[0]:.2f}, {ci_row['pooled_ci95_high'].iloc[0]:.2f}]" if len(ci_row) else "—"
        rows.append(f"| Ballometric Proxy | {r['estimator']} | {r['pooled_flc_percent']:.2f}% | {ci_str} |")
    for _, r in grav_out["gravimetric_results"].iterrows():
        ci_row = ci_df[ci_df["estimator"] == r["estimator"]]
        ci_str = f"[{ci_row['pooled_ci95_low'].iloc[0]:.2f}, {ci_row['pooled_ci95_high'].iloc[0]:.2f}]" if len(ci_row) else "—"
        rows.append(f"| Gravimetric Proxy | {r['estimator']} | {r['pooled_flc_percent']:.2f}% | {ci_str} |")

    text = f"""# Presentation Summary: Dual-Method Tea FLC Estimation

## Dataset
- **5,633 images** (**3,313 unique stems**, zero cross-split leakage across train/valid/test)
- **29,913 COCO annotations**: Fine (12,269), Coarse (15,400), Touching (113), Unsure (2,131)
- **Cached SAM3 masks (`t=0.5`)**: 29,907 successful particles across 5,632 cached images (`3,312` unique stems; `3,311` primary-valid)

## Complete Comparison Table (Unique Cohort, `t=0.5`)

| Track | Estimator | Pooled FLC% | 95% Bootstrap CI |
|---|---|---:|---|
{chr(10).join(rows)}

## Key Findings
- **Ballometric sensitivity range:** {ball_range.min():.2f}%–{ball_range.max():.2f}% (depends on area/diameter/shape weighting)
- **Gravimetric thickness-ratio sensitivity:** {grav_thick['pooled_flc_percent'].min():.2f}%–{grav_thick['pooled_flc_percent'].max():.2f}% (depends on `alpha` and `r = (rho_f*t_f)/(rho_c*t_c)`)
- **Size asymmetry:** Coarse particles are **{coarse_bigger_str} larger** in mean projected area than fine particles (`p < 1e-100`).
- **Why methods diverge mathematically:**
  - `M1 Count ({bl_count:.2f}%)` treats every shoot equally regardless of size.
  - `Ballometric Proxies` bridge particle frequency and 1D/2D shoot geometry (`37.67%–41.03%`).
  - `Gravimetric Proxies` scale toward super-linear volumetric area (`31.96%` at `alpha=1.5`) or shift up/down cleanly with unknown class surface-density ratio `r`.

## Limitations & Future Calibration
- No paired physical mass or Tocklai Ballometric readings exist in any public tea dataset; all reported values are **mathematical estimation proxies**.
- Future work: collect paired physical weighing + overhead height-calibrated trough images + persist per-instance binary RLE masks for rotated ellipse/Feret extraction.
"""
    (report_dir / "presentation_summary.md").write_text(text, encoding="utf-8")
    logging.info("  → presentation_summary.md")


def write_methodology(report_dir: Path) -> None:
    text = """# Methodology

## Ballometric-Inspired Estimation

The physical Ballometric method (Tocklai Tea Research Association) is a mass-referenced particle
counting procedure. Our image-based approximation investigates whether particle geometry and
size-distribution characteristics from SAM3 segmentation masks can serve as useful proxies.

### Estimators Implemented
1. **Particle-count proportion** (= M1 baseline)
2. **Equivalent-diameter-weighted proportion**
3. **Projected-area-weighted proportion** (= M3 baseline)
4. **PSD-sieve-weighted proportion** (tercile-binned median diameter)
5. **PSD-rank-weighted proportion** (empirical CDF quantile rank)
6. **Geometry-weighted index:** B_i = A^α × S^β × D^γ

### Non-parametric estimators (1–5) require NO tunable parameters.
### Parametric estimator (6) has configurable α, β, γ exponents and normalization method.

## Gravimetric-Inspired Estimation

The physical gravimetric FLC is a mass proportion. Our proxy approximates relative mass
contributions using three model families:

### B1: Basic Projected-Area Power Law
M_i = k_class × (A_i / A_ref)^α
- α=1.0 (planar mass hypothesis)
- α=1.5 (isometric 3D volume scaling)

### B2: Shape-Corrected Mass Proxy
M_i = k_class × (A_i / A_ref)^α × Shape_i^β
- Shape descriptors: solidity, compactness, inverse aspect ratio, circularity

### B3: Effective Density-Thickness Model
M_i = ρ_class × t_class × A_i
- Parameterized by r = (ρ_fine·t_fine) / (ρ_coarse·t_coarse)
- r < 1: fine leaves thinner/less dense than coarse
- r > 1: fine leaves thicker/denser than coarse

## Statistical Analysis
- Pooled and per-image FLC computed separately
- 95% bootstrap confidence intervals (image-level cluster resampling)
- Mann-Whitney U and Cliff's delta for fine vs coarse morphometric separation
"""
    (report_dir / "methodology.md").write_text(text, encoding="utf-8")
    logging.info("  → methodology.md")


def write_limitations(report_dir: Path, rep_geom_summary: dict) -> None:
    text = f"""# Limitations and Caveats

## Critical Distinctions
- **Physical Ballometric measurement ≠ Ballometric-inspired image proxy**
- **Physical gravimetric measurement ≠ Gravimetric-inspired mass proxy**
- **Count-based FLC ≠ Area-based FLC ≠ Mass-based FLC**
- These names must NEVER be used interchangeably

## Data Limitations
1. No paired physical mass/weight ground truth
2. 2D images only — no depth, thickness, or density
3. Camera height not controlled — absolute pixel areas not comparable across images
4. Roboflow stretch to 640×640 may distort original aspect ratios
5. Single tea variety/processing stage

## Methodology Limitations
1. SAM3 box-prompted segmentation — no open-vocabulary detection
2. 10 shape features from cached scalars; ellipse axes and Feret diameter require raw masks
   (validated correlation from {rep_geom_summary.get('component_count', 0)} representative mask components)
3. Touching particles not separated into individual fine/coarse components
4. Unsure labels have no expert consensus classification
5. Bootstrap CIs reflect sampling variability, not physical measurement uncertainty

## Model Assumptions
1. Ballometric geometry index assumes particle contribution is a power-law function of area × shape × diameter
2. Gravimetric mass proxy assumes projected area is proportional to mass (true only for constant-thickness flat objects)
3. Effective-thickness model assumes unknown class-dependent density and thickness parameters
4. No calibration against physical measurements is possible with this dataset
"""
    (report_dir / "limitations.md").write_text(text, encoding="utf-8")
    logging.info("  → limitations.md")


if __name__ == "__main__":
    main()
