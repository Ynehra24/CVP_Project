"""Publication-quality matplotlib visualizations for the Dual-Method FLC framework."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

# Consistent style
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 200,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "legend.fontsize": 8,
    "figure.figsize": (12, 7),
    "axes.grid": True,
    "grid.alpha": 0.3,
})

FINE_COLOR = "#2ecc71"
COARSE_COLOR = "#e74c3c"
BALL_COLOR = "#3498db"
GRAV_COLOR = "#9b59b6"
BASELINE_COLORS = {"M1": "#f39c12", "M2": "#e67e22", "M3a": "#e74c3c", "M3b": "#c0392b"}


def plot_estimator_comparison(
    baseline_df: pd.DataFrame,
    ball_df: pd.DataFrame,
    grav_df: pd.DataFrame,
    ci_df: pd.DataFrame,
    out_dir: Path,
) -> Path:
    """Bar chart comparing pooled FLC% across all estimator families with 95% bootstrap CIs."""
    fig, ax = plt.subplots(figsize=(14, 7))

    # Collect all estimators in display order
    items: list[tuple[str, float, float, float, str]] = []

    # Baselines from baseline_df (unique_all cohort)
    base = baseline_df[baseline_df["cohort"] == "unique_all"]
    for _, r in base.iterrows():
        ci_row = ci_df[ci_df["estimator"] == r["estimator"]]
        lo = float(ci_row["pooled_ci95_low"].iloc[0]) if len(ci_row) else r["pooled_flc_percent"]
        hi = float(ci_row["pooled_ci95_high"].iloc[0]) if len(ci_row) else r["pooled_flc_percent"]
        items.append((r["estimator"], r["pooled_flc_percent"], lo, hi, "#e67e22"))

    # Ballometric
    for _, r in ball_df.iterrows():
        ci_row = ci_df[ci_df["estimator"] == r["estimator"]]
        lo = float(ci_row["pooled_ci95_low"].iloc[0]) if len(ci_row) else r["pooled_flc_percent"]
        hi = float(ci_row["pooled_ci95_high"].iloc[0]) if len(ci_row) else r["pooled_flc_percent"]
        items.append((r["estimator"], r["pooled_flc_percent"], lo, hi, BALL_COLOR))

    # Gravimetric
    for _, r in grav_df.iterrows():
        ci_row = ci_df[ci_df["estimator"] == r["estimator"]]
        lo = float(ci_row["pooled_ci95_low"].iloc[0]) if len(ci_row) else r["pooled_flc_percent"]
        hi = float(ci_row["pooled_ci95_high"].iloc[0]) if len(ci_row) else r["pooled_flc_percent"]
        items.append((r["estimator"], r["pooled_flc_percent"], lo, hi, GRAV_COLOR))

    names = [_shorten(it[0]) for it in items]
    vals = [it[1] for it in items]
    lo_err = [it[1] - it[2] for it in items]
    hi_err = [it[3] - it[1] for it in items]
    colors = [it[4] for it in items]

    x = np.arange(len(names))
    bars = ax.bar(x, vals, color=colors, edgecolor="white", linewidth=0.5)
    ax.errorbar(x, vals, yerr=[lo_err, hi_err], fmt="none", ecolor="black", capsize=3, linewidth=1)

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Pooled FLC (%)")
    ax.set_title("Estimator Comparison: Pooled Fine Leaf Content (%) with 95% Bootstrap CI\n(Unique Images, threshold=0.5)")
    ax.set_ylim(0, max(vals) * 1.15)

    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3, f"{v:.1f}%", ha="center", va="bottom", fontsize=7)

    # Legend patches
    from matplotlib.patches import Patch
    ax.legend(
        handles=[
            Patch(facecolor="#e67e22", label="Baseline (M1-M3)"),
            Patch(facecolor=BALL_COLOR, label="Ballometric-Inspired"),
            Patch(facecolor=GRAV_COLOR, label="Gravimetric-Inspired"),
        ],
        loc="upper right",
    )
    fig.tight_layout()
    path = out_dir / "estimator_comparison.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_particle_size_distributions(pf_df: pd.DataFrame, out_dir: Path) -> Path:
    """Overlaid fine/coarse histograms of equivalent diameter and mask area."""
    ok = pf_df[(pf_df["segmentation_status"] == "success") & pf_df["class_label"].isin(["fine", "coarse"])]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    metrics = [
        ("equivalent_diameter_pixels", "Equivalent Diameter (px)", False),
        ("mask_area_pixels", "Projected Area (px²)", True),
        ("solidity", "Solidity", False),
        ("circularity", "Circularity", False),
    ]

    for ax, (col, label, use_log) in zip(axes.ravel(), metrics):
        f_vals = ok.loc[ok["class_label"] == "fine", col].dropna()
        c_vals = ok.loc[ok["class_label"] == "coarse", col].dropna()

        if use_log:
            f_vals = np.log10(np.clip(f_vals, 1, None))
            c_vals = np.log10(np.clip(c_vals, 1, None))
            label = f"log₁₀({label})"

        bins = np.linspace(
            min(f_vals.min(), c_vals.min()),
            max(f_vals.max(), c_vals.max()),
            60,
        )
        ax.hist(f_vals, bins=bins, alpha=0.55, color=FINE_COLOR, label=f"Fine (n={len(f_vals):,})", density=True)
        ax.hist(c_vals, bins=bins, alpha=0.55, color=COARSE_COLOR, label=f"Coarse (n={len(c_vals):,})", density=True)
        ax.axvline(f_vals.median(), color=FINE_COLOR, linestyle="--", linewidth=1.5, label=f"Fine median={f_vals.median():.1f}")
        ax.axvline(c_vals.median(), color=COARSE_COLOR, linestyle="--", linewidth=1.5, label=f"Coarse median={c_vals.median():.1f}")
        ax.set_xlabel(label)
        ax.set_ylabel("Density")
        ax.legend(fontsize=7)

    fig.suptitle("Particle Size & Shape Distributions: Fine vs Coarse (Unique Images, t=0.5)", fontsize=13)
    fig.tight_layout()
    path = out_dir / "particle_size_distributions.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_sensitivity_curves(ball_sens_df: pd.DataFrame, grav_thick_df: pd.DataFrame, out_dir: Path) -> Path:
    """Line plots showing Ballometric alpha sweep and Gravimetric thickness-ratio sweep."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Ballometric: alpha sweep with beta=0.5, gamma=0.5 (default shape+norm)
    ax = axes[0]
    sub = ball_sens_df[
        (ball_sens_df["sweep_group"] == "alpha_beta_gamma_grid")
        & (ball_sens_df["beta"] == 0.5)
        & (ball_sens_df["gamma"] == 0.5)
    ].sort_values("alpha")
    if len(sub):
        ax.plot(sub["alpha"], sub["pooled_flc_percent"], "o-", color=BALL_COLOR, label="Pooled FLC%")
        ax.fill_between(
            sub["alpha"],
            sub["mean_per_image_flc_percent"] - sub["std_per_image_flc_percent"],
            sub["mean_per_image_flc_percent"] + sub["std_per_image_flc_percent"],
            alpha=0.2, color=BALL_COLOR,
        )
        ax.plot(sub["alpha"], sub["mean_per_image_flc_percent"], "s--", color=BALL_COLOR, alpha=0.6, label="Mean per-image")
    ax.set_xlabel("α (area exponent)")
    ax.set_ylabel("FLC (%)")
    ax.set_title("Ballometric Geometry Index\nα sweep (β=0.5, γ=0.5, solidity)")
    ax.legend()

    # Gravimetric: thickness ratio sweep at alpha=1.0
    ax = axes[1]
    sub = grav_thick_df[grav_thick_df["alpha"] == 1.0].sort_values("thickness_density_ratio_r")
    if len(sub):
        ax.plot(sub["thickness_density_ratio_r"], sub["pooled_flc_percent"], "o-", color=GRAV_COLOR, label="Pooled FLC%")
        ax.fill_between(
            sub["thickness_density_ratio_r"],
            sub["mean_per_image_flc_percent"] - sub["std_per_image_flc_percent"],
            sub["mean_per_image_flc_percent"] + sub["std_per_image_flc_percent"],
            alpha=0.2, color=GRAV_COLOR,
        )
        ax.plot(sub["thickness_density_ratio_r"], sub["mean_per_image_flc_percent"], "s--", color=GRAV_COLOR, alpha=0.6, label="Mean per-image")
    ax.set_xlabel("r = (ρ_fine·t_fine) / (ρ_coarse·t_coarse)")
    ax.set_ylabel("FLC (%)")
    ax.set_title("Gravimetric Effective-Thickness (B3)\nr sweep (α=1.0)")
    ax.legend()

    fig.suptitle("Parameter Sensitivity Analysis", fontsize=13)
    fig.tight_layout()
    path = out_dir / "sensitivity_curves.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_parameter_heatmaps(ball_sens_df: pd.DataFrame, grav_thick_df: pd.DataFrame, out_dir: Path) -> Path:
    """2D heatmaps: Ballometric (alpha vs gamma) and Gravimetric (alpha vs thickness ratio)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Ballometric alpha x gamma at beta=0.5
    ax = axes[0]
    sub = ball_sens_df[
        (ball_sens_df["sweep_group"] == "alpha_beta_gamma_grid") & (ball_sens_df["beta"] == 0.5)
    ]
    if len(sub):
        piv = sub.pivot_table(index="gamma", columns="alpha", values="pooled_flc_percent")
        im = ax.imshow(piv.values, aspect="auto", cmap="RdYlBu_r", origin="lower")
        ax.set_xticks(range(len(piv.columns)))
        ax.set_xticklabels([f"{v:.2f}" for v in piv.columns], fontsize=8)
        ax.set_yticks(range(len(piv.index)))
        ax.set_yticklabels([f"{v:.2f}" for v in piv.index], fontsize=8)
        ax.set_xlabel("α (area exponent)")
        ax.set_ylabel("γ (diameter exponent)")
        ax.set_title("Ballometric FLC% (β=0.5, solidity)")
        for i in range(len(piv.index)):
            for j in range(len(piv.columns)):
                ax.text(j, i, f"{piv.values[i, j]:.1f}", ha="center", va="center", fontsize=7, color="black")
        plt.colorbar(im, ax=ax, label="FLC%")

    # Gravimetric alpha x r
    ax = axes[1]
    sub = grav_thick_df.copy()
    if len(sub):
        piv = sub.pivot_table(index="thickness_density_ratio_r", columns="alpha", values="pooled_flc_percent")
        im = ax.imshow(piv.values, aspect="auto", cmap="PuBuGn", origin="lower")
        ax.set_xticks(range(len(piv.columns)))
        ax.set_xticklabels([f"{v:.2f}" for v in piv.columns], fontsize=8)
        ax.set_yticks(range(len(piv.index)))
        ax.set_yticklabels([f"{v:.2f}" for v in piv.index], fontsize=8)
        ax.set_xlabel("α (area power exponent)")
        ax.set_ylabel("r (density·thickness ratio)")
        ax.set_title("Gravimetric B3 FLC%")
        for i in range(len(piv.index)):
            for j in range(len(piv.columns)):
                ax.text(j, i, f"{piv.values[i, j]:.1f}", ha="center", va="center", fontsize=7, color="black")
        plt.colorbar(im, ax=ax, label="FLC%")

    fig.suptitle("Parameter Sensitivity Heatmaps", fontsize=13)
    fig.tight_layout()
    path = out_dir / "parameter_heatmaps.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_fine_coarse_geometry(psd_df: pd.DataFrame, morph_tests_df: pd.DataFrame, out_dir: Path) -> Path:
    """Grouped bar chart of median fine/coarse geometry with statistical significance markers."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Size metrics
    ax = axes[0]
    size_metrics = ["mask_area_pixels", "equivalent_diameter_pixels", "perimeter_pixels", "convex_hull_area_pixels"]
    sub = psd_df[(psd_df["class_label"].isin(["fine", "coarse"])) & (psd_df["metric"].isin(size_metrics))]
    if len(sub):
        x_labels = [_shorten(m) for m in size_metrics]
        fine_meds = [float(sub.loc[(sub["metric"] == m) & (sub["class_label"] == "fine"), "median"].iloc[0]) for m in size_metrics]
        coarse_meds = [float(sub.loc[(sub["metric"] == m) & (sub["class_label"] == "coarse"), "median"].iloc[0]) for m in size_metrics]
        x = np.arange(len(x_labels))
        w = 0.35
        ax.bar(x - w / 2, fine_meds, w, color=FINE_COLOR, label="Fine", edgecolor="white")
        ax.bar(x + w / 2, coarse_meds, w, color=COARSE_COLOR, label="Coarse", edgecolor="white")
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel("Median value (pixels / px²)")
        ax.set_title("Size Metrics: Fine vs Coarse")
        ax.legend()
        ax.set_yscale("log")

    # Shape metrics
    ax = axes[1]
    shape_metrics = ["aspect_ratio", "solidity", "extent_fill_ratio", "circularity", "compactness_schwartzberg"]
    sub = psd_df[(psd_df["class_label"].isin(["fine", "coarse"])) & (psd_df["metric"].isin(shape_metrics))]
    if len(sub):
        x_labels = [_shorten(m) for m in shape_metrics]
        fine_meds = [float(sub.loc[(sub["metric"] == m) & (sub["class_label"] == "fine"), "median"].iloc[0]) for m in shape_metrics]
        coarse_meds = [float(sub.loc[(sub["metric"] == m) & (sub["class_label"] == "coarse"), "median"].iloc[0]) for m in shape_metrics]
        x = np.arange(len(x_labels))
        w = 0.35
        ax.bar(x - w / 2, fine_meds, w, color=FINE_COLOR, label="Fine", edgecolor="white")
        ax.bar(x + w / 2, coarse_meds, w, color=COARSE_COLOR, label="Coarse", edgecolor="white")
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel("Median value")
        ax.set_title("Shape Metrics: Fine vs Coarse")
        ax.legend()

        # Add significance stars from morph tests
        for i, m in enumerate(shape_metrics):
            trow = morph_tests_df[morph_tests_df["metric"] == m]
            if len(trow):
                p = float(trow["mann_whitney_p"].iloc[0])
                star = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
                ymax = max(fine_meds[i], coarse_meds[i])
                ax.text(i, ymax * 1.03, star, ha="center", fontsize=8, color="navy")

    fig.suptitle("Fine vs Coarse Particle Geometry Comparison", fontsize=13)
    fig.tight_layout()
    path = out_dir / "fine_coarse_geometry.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_flc_distributions(per_image_df: pd.DataFrame, out_dir: Path) -> Path:
    """Box+violin plots of per-image FLC% across estimator families."""
    fig, ax = plt.subplots(figsize=(14, 7))

    cols_to_plot = [
        ("m1_count_flc_percent", "M1 Count"),
        ("m2_bbox_flc_percent", "M2 BBox"),
        ("m3_mask_union_flc_percent", "M3a Union"),
    ]
    # Add ballometric columns if present
    for c in per_image_df.columns:
        if c.startswith("ballometric_") and c.endswith("_flc_percent"):
            cols_to_plot.append((c, _shorten(c.replace("_flc_percent", ""))))
    # Add gravimetric columns if present
    for c in per_image_df.columns:
        if c.startswith("gravimetric_") and c.endswith("_flc_percent"):
            cols_to_plot.append((c, _shorten(c.replace("_flc_percent", ""))))

    data = []
    labels = []
    for col, label in cols_to_plot:
        if col in per_image_df.columns:
            vals = per_image_df[col].dropna().to_numpy()
            data.append(vals)
            labels.append(label)

    if data:
        parts = ax.violinplot(data, showextrema=False, showmedians=False)
        for pc in parts["bodies"]:
            pc.set_alpha(0.3)
        bp = ax.boxplot(data, patch_artist=True, widths=0.3, showfliers=False)
        for patch, d in zip(bp["boxes"], data):
            patch.set_facecolor("lightblue")
            patch.set_alpha(0.7)
        ax.set_xticks(range(1, len(labels) + 1))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax.set_ylabel("Per-Image FLC (%)")
        ax.set_title("Per-Image FLC% Distribution by Estimator (Unique Images, t=0.5)")

    fig.tight_layout()
    path = out_dir / "flc_distributions.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_ambiguity_analysis(amb_df: pd.DataFrame, out_dir: Path) -> Path:
    """Grouped bar chart showing FLC% under different ambiguity strategies for key estimators."""
    fig, ax = plt.subplots(figsize=(14, 7))

    key_estimators = [
        "M1_annotation_count",
        "M3a_sam3_mask_union",
        "M3b_sam3_mask_instance",
        "Ballometric_A3_5_geometry_index",
        "Gravimetric_B1_planar_a10",
        "Gravimetric_B1_allometric_a15",
    ]
    scenarios = amb_df["scenario"].unique()
    n_scen = len(scenarios)

    est_avail = [e for e in key_estimators if e in amb_df["estimator"].values]
    x = np.arange(len(est_avail))
    width = 0.8 / n_scen
    cmap = plt.cm.Set2(np.linspace(0, 1, n_scen))

    for i, scen in enumerate(scenarios):
        vals = []
        for est in est_avail:
            row = amb_df[(amb_df["estimator"] == est) & (amb_df["scenario"] == scen)]
            vals.append(float(row["pooled_flc_percent"].iloc[0]) if len(row) else 0.0)
        ax.bar(x + i * width - 0.4 + width / 2, vals, width, label=_shorten(scen), color=cmap[i], edgecolor="white", linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels([_shorten(e) for e in est_avail], rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("Pooled FLC (%)")
    ax.set_title("Ambiguous Label Sensitivity: FLC% Under Different Strategies")
    ax.legend(fontsize=7, ncol=2, loc="upper left")
    fig.tight_layout()
    path = out_dir / "ambiguity_analysis.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_robustness_analysis(rob_df: pd.DataFrame, out_dir: Path) -> Path:
    """Split consistency and threshold stability plots."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Cross-split
    ax = axes[0]
    cs = rob_df[rob_df["analysis_type"] == "cross_split_cohort"]
    if len(cs):
        est_cols = [c for c in cs.columns if c.endswith("_pooled")]
        x_labels = cs["cohort_or_threshold"].tolist()
        x = np.arange(len(x_labels))
        w = 0.8 / len(est_cols)
        cmap = plt.cm.tab10(np.linspace(0, 1, len(est_cols)))
        for i, col in enumerate(est_cols):
            ax.bar(x + i * w - 0.4 + w / 2, cs[col].to_numpy(), w, label=_shorten(col.replace("_pooled", "")), color=cmap[i], edgecolor="white", linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, rotation=45, ha="right", fontsize=7)
        ax.set_ylabel("Pooled FLC (%)")
        ax.set_title("Cross-Split Consistency (t=0.5)")
        ax.legend(fontsize=6, ncol=2)

    # Threshold sweep
    ax = axes[1]
    ts = rob_df[rob_df["analysis_type"] == "sam3_threshold_sweep_unique_all"]
    if len(ts):
        est_cols = [c for c in ts.columns if c.endswith("_pooled")]
        thresholds = ts["cohort_or_threshold"].str.extract(r"(\d+\.\d+)")[0].astype(float).tolist()
        for col in est_cols:
            ax.plot(thresholds, ts[col].to_numpy(), "o-", label=_shorten(col.replace("_pooled", "")), linewidth=1.5)
        ax.set_xlabel("SAM3 Mask Threshold")
        ax.set_ylabel("Pooled FLC (%)")
        ax.set_title("Threshold Stability (Unique All)")
        ax.legend(fontsize=6, ncol=2)

    fig.suptitle("Robustness Analysis", fontsize=13)
    fig.tight_layout()
    path = out_dir / "robustness_analysis.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_morphometric_comparison(morph_df: pd.DataFrame, out_dir: Path) -> Path:
    """Cliff's delta effect-size lollipop chart for fine-vs-coarse morphometric separation."""
    fig, ax = plt.subplots(figsize=(10, 6))
    if len(morph_df):
        morph_df = morph_df.sort_values("cliffs_delta")
        y = np.arange(len(morph_df))
        ax.hlines(y, 0, morph_df["cliffs_delta"], color="steelblue", linewidth=2)
        ax.plot(morph_df["cliffs_delta"], y, "o", color="steelblue", markersize=8)
        for i, (_, r) in enumerate(morph_df.iterrows()):
            star = "***" if r["mann_whitney_p"] < 0.001 else "**" if r["mann_whitney_p"] < 0.01 else "*" if r["mann_whitney_p"] < 0.05 else ""
            ax.text(r["cliffs_delta"] + 0.01, i, f"{r['cliffs_delta']:.3f} {star}", va="center", fontsize=8)
        ax.set_yticks(y)
        ax.set_yticklabels([_shorten(m) for m in morph_df["metric"]], fontsize=9)
        ax.axvline(0, color="gray", linewidth=0.8, linestyle="--")
        ax.set_xlabel("Cliff's δ (negative = fine < coarse)")
        ax.set_title("Morphometric Separation: Fine vs Coarse (Cliff's δ)")
    fig.tight_layout()
    path = out_dir / "morphometric_effect_sizes.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def generate_particle_geometry_examples(
    v3_dir: Path,
    v4_dir: Path,
    dataset_root: Path,
    pf_unique: pd.DataFrame,
    out_dir: Path,
    *,
    mask_threshold: float = 0.5,
    max_examples: int = 8,
) -> list[Path]:
    """Render side-by-side tea images + cached SAM3 class masks + convex hull / ellipse / Feret overlays."""
    import cv2
    from PIL import Image

    out_dir.mkdir(parents=True, exist_ok=True)
    exp_tag = f"threshold_{int(round(mask_threshold * 10)):02d}"
    saved: list[Path] = []

    candidates: list[tuple[str, Path, str, Path]] = []
    for split, run_dir in (("train", Path(v3_dir)), ("valid", Path(v4_dir)), ("test", Path(v4_dir))):
        ov_dir = run_dir / "visualisations" / "overlays"
        mask_dir = run_dir / "visualisations" / "masks"
        if not mask_dir.is_dir():
            continue
        for f_png in sorted(mask_dir.glob(f"*_{exp_tag}_fine.png")):
            stem_tag = f_png.name[: -len(f"_{exp_tag}_fine.png")]
            # Prefix looks like <img_id>_<fname_with_underscores>
            parts = stem_tag.split("_", 1)
            if len(parts) < 2:
                continue
            ov_path = ov_dir / f"{stem_tag}_{exp_tag}.png"
            # Match file_name back via pf_unique suffix or split image dir
            c_png = mask_dir / f"{stem_tag}_{exp_tag}_coarse.png"
            if c_png.is_file() and ov_path.is_file():
                candidates.append((split, run_dir, stem_tag, f_png))

    seen_stems: set[str] = set()
    for split, run_dir, stem_tag, f_png in candidates:
        if stem_tag in seen_stems:
            continue
        seen_stems.add(stem_tag)
        if len(saved) >= max_examples:
            break

        mask_dir = run_dir / "visualisations" / "masks"
        ov_path = run_dir / "visualisations" / "overlays" / f"{stem_tag}_{exp_tag}.png"
        c_png = mask_dir / f"{stem_tag}_{exp_tag}_coarse.png"

        # Match particles belonging to this image
        img_id_str, norm_fn = stem_tag.split("_", 1)
        # Reconstruct pattern: replace last _jpg -> .jpg and _rf_ -> .rf.
        cand_fn = norm_fn.replace("_jpg_rf_", "_jpg.rf.") + ".jpg"
        sub_pf = pf_unique[(pf_unique["file_name"] == cand_fn) & (pf_unique["segmentation_status"] == "success")]
        if len(sub_pf) == 0:
            continue

        img_split = str(sub_pf["source_split"].iloc[0])
        raw_img_path = Path(dataset_root) / img_split / cand_fn
        if not raw_img_path.is_file():
            continue

        raw_img = np.array(Image.open(raw_img_path).convert("RGB"))
        ov_img = np.array(Image.open(ov_path).convert("RGB"))
        f_arr = np.array(Image.open(f_png).convert("L"))
        c_arr = np.array(Image.open(c_png).convert("L"))
        f_bin = ((f_arr[38:, :] if f_arr.shape[0] > 640 else f_arr) > 127).astype(np.uint8)
        c_bin = ((c_arr[38:, :] if c_arr.shape[0] > 640 else c_arr) > 127).astype(np.uint8)

        # Render contours + convex hulls on black canvas
        geom_canvas = raw_img.copy()
        for cls_bin, col_rgb in ((c_bin, (231, 76, 60)), (f_bin, (46, 204, 113))):
            contours, _ = cv2.findContours(cls_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                if cv2.contourArea(cnt) < 50:
                    continue
                hull = cv2.convexHull(cnt)
                cv2.drawContours(geom_canvas, [hull], -1, (241, 196, 15), 2)
                cv2.drawContours(geom_canvas, [cnt], -1, col_rgb, 2)
                rect = cv2.minAreaRect(cnt)
                box = np.int32(cv2.boxPoints(rect))
                cv2.drawContours(geom_canvas, [box], -1, (52, 152, 219), 1)

        fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
        axes[0].imshow(raw_img)
        axes[0].set_title(f"Original ({img_split})")
        axes[0].axis("off")

        axes[1].imshow(ov_img)
        axes[1].set_title(f"SAM3 Seg Overlay (t={mask_threshold:.1f})")
        axes[1].axis("off")

        axes[2].imshow(geom_canvas)
        axes[2].set_title("Contours (F/C) + Convex Hull (Yellow) + Rotated BBox (Blue)")
        axes[2].axis("off")

        f_sub = sub_pf[sub_pf["class_label"] == "fine"]
        c_sub = sub_pf[sub_pf["class_label"] == "coarse"]
        subtitle = (
            f"{cand_fn} | Fine: n={len(f_sub)}, med_D={f_sub['equivalent_diameter_pixels'].median() if len(f_sub) else 0:.1f}px, "
            f"med_Sol={f_sub['solidity'].median() if len(f_sub) else 0:.2f} | "
            f"Coarse: n={len(c_sub)}, med_D={c_sub['equivalent_diameter_pixels'].median() if len(c_sub) else 0:.1f}px, "
            f"med_Sol={c_sub['solidity'].median() if len(c_sub) else 0:.2f}"
        )
        fig.suptitle(subtitle, fontsize=9)
        fig.tight_layout()
        out_path = out_dir / f"geom_example_{len(saved)+1:02d}_{img_split}.png"
        fig.savefig(out_path)
        plt.close(fig)
        saved.append(out_path)

    return saved


def generate_comparison_overlays(
    dataset_root: Path,
    v3_dir: Path,
    v4_dir: Path,
    pi_merged: pd.DataFrame,
    out_dir: Path,
    *,
    mask_threshold: float = 0.5,
    max_examples: int = 8,
) -> list[Path]:
    """Render multi-estimator comparison cards pairing cached overlays with per-image FLC% readouts."""
    from PIL import Image

    out_dir.mkdir(parents=True, exist_ok=True)
    exp_tag = f"threshold_{int(round(mask_threshold * 10)):02d}"
    saved: list[Path] = []

    overlay_files: list[tuple[Path, str]] = []
    per_src = max(1, max_examples // 2)
    for tag, rdir in (("V3", Path(v3_dir)), ("V4", Path(v4_dir))):
        ov_dir = rdir / "visualisations" / "instance_overlays"
        if ov_dir.is_dir():
            for p in sorted(ov_dir.glob(f"*_{exp_tag}_instances.png"))[:per_src]:
                overlay_files.append((p, tag))

    for ov_path, src_tag in overlay_files:
        if len(saved) >= max_examples:
            break
        stem_tag = ov_path.name[: -len(f"_{exp_tag}_instances.png")]
        parts = stem_tag.split("_", 1)
        if len(parts) < 2:
            continue
        cand_fn = parts[1].replace("_jpg_rf_", "_jpg.rf.") + ".jpg"
        row_df = pi_merged[pi_merged["file_name"] == cand_fn]
        if len(row_df) == 0:
            continue
        r = row_df.iloc[0]
        split = str(r["source_split"])
        raw_path = Path(dataset_root) / split / cand_fn
        if not raw_path.is_file():
            continue

        fig = plt.figure(figsize=(14, 5.2))
        gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 1.1, 1.2])
        ax0 = fig.add_subplot(gs[0])
        ax1 = fig.add_subplot(gs[1])
        ax2 = fig.add_subplot(gs[2])

        ax0.imshow(np.array(Image.open(raw_path).convert("RGB")))
        ax0.set_title(f"Original Image ({split})")
        ax0.axis("off")

        ax1.imshow(np.array(Image.open(ov_path).convert("RGB")))
        ax1.set_title("SAM3 Instance Overlay")
        ax1.axis("off")

        labels = [
            "M1 Count",
            "M2 BBox",
            "M3a Mask Union",
            "Ballometric Equiv-Diam",
            "Ballometric Geom Index",
            "Gravimetric B1 (a=1.0)",
            "Gravimetric B1 (a=1.5)",
            "Gravimetric B2 Solidity",
        ]
        vals = [
            r.get("m1_count_flc_percent", np.nan),
            r.get("m2_bbox_flc_percent", np.nan),
            r.get("m3_mask_union_flc_percent", np.nan),
            r.get("ballometric_equiv_diameter_weighted_flc_percent", np.nan),
            r.get("ballometric_geometry_weighted_index_flc_percent", np.nan),
            r.get("gravimetric_b1_planar_a10_flc_percent", np.nan),
            r.get("gravimetric_b1_allometric_a15_flc_percent", np.nan),
            r.get("gravimetric_b2_shape_solidity_a10_b05_flc_percent", np.nan),
        ]
        cols = ["#e67e22", "#e67e22", "#c0392b", BALL_COLOR, BALL_COLOR, GRAV_COLOR, GRAV_COLOR, GRAV_COLOR]
        y = np.arange(len(labels))
        ax2.barh(y, vals, color=cols, edgecolor="white")
        ax2.set_yticks(y)
        ax2.set_yticklabels(labels, fontsize=8)
        ax2.invert_yaxis()
        ax2.set_xlim(0, 108)
        ax2.set_xlabel("Estimated FLC (%)")
        ax2.set_title("Per-Image Dual-Method FLC Comparison")
        for i, v in enumerate(vals):
            if np.isfinite(v):
                ax2.text(v + 1.2, i, f"{v:.1f}%", va="center", fontsize=8)

        fig.suptitle(f"{cand_fn} ({src_tag} / {split})", fontsize=10)
        fig.tight_layout()
        out_path = out_dir / f"comparison_overlay_{len(saved)+1:02d}_{split}.png"
        fig.savefig(out_path)
        plt.close(fig)
        saved.append(out_path)

    return saved


def _shorten(name: str) -> str:
    """Abbreviate long estimator/metric names for plot labels."""
    replacements = {
        "ballometric_": "Ball.",
        "gravimetric_": "Grav.",
        "mask_area_pixels": "MaskArea",
        "equivalent_diameter_pixels": "EquivDiam",
        "perimeter_pixels": "Perimeter",
        "convex_hull_area_pixels": "HullArea",
        "bbox_major_span_pixels": "BBoxMajor",
        "bbox_minor_span_pixels": "BBoxMinor",
        "compactness_schwartzberg": "Compact",
        "extent_fill_ratio": "Extent",
        "aspect_ratio": "AspectR",
        "solidity": "Solidity",
        "circularity": "Circular",
        "count_proportion": "Count",
        "equiv_diameter_weighted": "EquivDiam",
        "projected_area_weighted": "ProjArea",
        "psd_sieve_weighted": "PSD-Sieve",
        "psd_rank_weighted": "PSD-Rank",
        "geometry_weighted_index": "GeomIdx",
        "b1_planar_a10": "B1-Plan",
        "b1_allometric_a15": "B1-Allo",
        "b2_shape_solidity_a10_b05": "B2-Sol",
        "b2_shape_solidity_a15_b05": "B2-Sol1.5",
        "b2_shape_inv_ar_a10_b05": "B2-InvAR",
        "b3_thickness_r075": "B3-r.75",
        "b3_thickness_r100": "B3-r1.0",
        "b3_thickness_r125": "B3-r1.25",
        "M1_annotation_count": "M1-Count",
        "M2_bbox_area": "M2-BBox",
        "M3a_sam3_mask_union": "M3a-Union",
        "M3b_sam3_mask_instance_sum": "M3b-InstSum",
        "strategy1_exclude": "Excl.",
        "strategy2_fractional": "Frac.",
        "strategy3_conservative": "Cons.",
        "m1_count": "M1-Count",
        "m2_bbox": "M2-BBox",
        "m3a_mask_union": "M3a-Union",
        "m3_mask_union": "M3a-Union",
        "m3_mask_instance": "M3b-Inst",
        "_flc_percent": "",
        "Ballometric_A3_2_equiv_diam": "Ball-Diam",
        "Ballometric_A3_5_geometry_index": "Ball-Geom",
        "Gravimetric_B1_planar_a10": "Grav-B1",
        "Gravimetric_B1_allometric_a15": "Grav-B1a",
        "Gravimetric_B2_shape_solidity": "Grav-B2",
    }
    s = str(name)
    for old, new in replacements.items():
        s = s.replace(old, new)
    return s.strip("_- ")
