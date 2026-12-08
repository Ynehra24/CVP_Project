"""Method A: Ballometric-inspired particle geometry & size-distribution FLC estimation proxies."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def safe_pct(num: float, den: float) -> float:
    return float(100.0 * num / den) if den > 0 else float("nan")


def compute_particle_size_distributions(pf_df: pd.DataFrame, cohort_name: str = "unique_all") -> pd.DataFrame:
    """Compute separate fine and coarse particle geometry distributions and fine/coarse ratios."""
    ok = pf_df[(pf_df["segmentation_status"] == "success") & (pf_df["class_label"].isin(["fine", "coarse"]))].copy()
    metrics = [
        "mask_area_pixels",
        "equivalent_diameter_pixels",
        "perimeter_pixels",
        "convex_hull_area_pixels",
        "bbox_major_span_pixels",
        "bbox_minor_span_pixels",
        "aspect_ratio",
        "solidity",
        "extent_fill_ratio",
        "circularity",
        "compactness_schwartzberg",
    ]
    rows: list[dict[str, Any]] = []
    for metric in metrics:
        cls_stats: dict[str, dict[str, float]] = {}
        for cls in ("fine", "coarse"):
            vals = ok.loc[ok["class_label"] == cls, metric].dropna().to_numpy(dtype=np.float64)
            q05, q10, q25, q50, q75, q90, q95 = np.percentile(vals, [5, 10, 25, 50, 75, 90, 95])
            st = {
                "cohort": cohort_name,
                "metric": metric,
                "class_label": cls,
                "n_particles": int(len(vals)),
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)),
                "median": float(q50),
                "iqr": float(q75 - q25),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
                "q05": float(q05),
                "q10": float(q10),
                "q25": float(q25),
                "q75": float(q75),
                "q90": float(q90),
                "q95": float(q95),
            }
            cls_stats[cls] = st
            rows.append({**st, "fine_to_coarse_mean_ratio": np.nan, "fine_to_coarse_median_ratio": np.nan})

        # Add summary ratio row
        f_mean, c_mean = cls_stats["fine"]["mean"], cls_stats["coarse"]["mean"]
        f_med, c_med = cls_stats["fine"]["median"], cls_stats["coarse"]["median"]
        rows.append(
            {
                "cohort": cohort_name,
                "metric": metric,
                "class_label": "fine_to_coarse_ratio",
                "n_particles": int(cls_stats["fine"]["n_particles"] + cls_stats["coarse"]["n_particles"]),
                "mean": float(f_mean / c_mean) if c_mean != 0 else np.nan,
                "std": np.nan,
                "median": float(f_med / c_med) if c_med != 0 else np.nan,
                "iqr": np.nan,
                "min": np.nan,
                "max": np.nan,
                "q05": np.nan,
                "q10": np.nan,
                "q25": np.nan,
                "q75": np.nan,
                "q90": np.nan,
                "q95": np.nan,
                "fine_to_coarse_mean_ratio": float(f_mean / c_mean) if c_mean != 0 else np.nan,
                "fine_to_coarse_median_ratio": float(f_med / c_med) if c_med != 0 else np.nan,
            }
        )
    return pd.DataFrame(rows)


def _normalize_feature(vals: np.ndarray, method: str, ref_median: float | None = None) -> np.ndarray:
    """Normalize a positive geometric feature cleanly under explicitly named normalization modes."""
    vals = vals.astype(np.float64)
    if method == "median_ratio_scaled":
        med = float(np.median(vals)) if ref_median is None else float(ref_median)
        return np.clip(vals / (med if med > 0 else 1.0), 1e-6, None)
    if method == "minmax_0_1":
        vmin, vmax = float(np.min(vals)), float(np.max(vals))
        span = vmax - vmin if vmax > vmin else 1.0
        # Add small epsilon so zero-minimum particles keep strictly positive exponent base
        return 0.01 + 0.99 * ((vals - vmin) / span)
    if method == "zscore_positive":
        mu, sd = float(np.mean(vals)), float(np.std(vals, ddof=1))
        z = (vals - mu) / (sd if sd > 0 else 1.0)
        # Softplus shift to strictly positive scale while preserving relative dispersion
        return np.log1p(np.exp(np.clip(z, -20.0, 20.0)))
    raise ValueError(f"Unknown normalization method: {method}")


def compute_ballometric_weights(
    df: pd.DataFrame,
    *,
    alpha: float = 0.5,
    beta: float = 0.5,
    gamma: float = 0.5,
    shape_col: str = "solidity",
    normalization: str = "median_ratio_scaled",
    ref_stats: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Compute parameterized Ballometric-inspired particle contribution B_i = A^alpha * S^beta * D^gamma."""
    area = df["mask_area_pixels"].to_numpy(dtype=np.float64)
    diam = df["equivalent_diameter_pixels"].to_numpy(dtype=np.float64)
    shape_raw = df[shape_col].fillna(df[shape_col].median()).to_numpy(dtype=np.float64)

    if ref_stats is None:
        a_med = float(np.median(area))
        d_med = float(np.median(diam))
        s_med = float(np.median(shape_raw))
    else:
        a_med = float(ref_stats["area_median"])
        d_med = float(ref_stats["diam_median"])
        s_med = float(ref_stats[f"{shape_col}_median"])

    if normalization == "median_ratio_scaled":
        a_norm = np.clip(area / (a_med if a_med > 0 else 1.0), 1e-6, None)
        d_norm = np.clip(diam / (d_med if d_med > 0 else 1.0), 1e-6, None)
        # Keep bounded shape descriptors directly in [0, 1] under median_ratio_scaled or clip positive
        s_norm = np.clip(shape_raw, 1e-4, None)
    else:
        a_norm = _normalize_feature(area, normalization)
        d_norm = _normalize_feature(diam, normalization)
        s_norm = _normalize_feature(shape_raw, normalization)

    weights = (a_norm**alpha) * (s_norm**beta) * (d_norm**gamma)
    used_refs = {"area_median": a_med, "diam_median": d_med, f"{shape_col}_median": s_med}
    return weights, used_refs


def evaluate_ballometric_estimators(
    pf_df: pd.DataFrame,
    *,
    alpha: float = 0.5,
    beta: float = 0.5,
    gamma: float = 0.5,
    shape_col: str = "solidity",
    normalization: str = "median_ratio_scaled",
    ref_stats: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Evaluate all 5 Ballometric-inspired proxies (pooled + per-image) on primary fine/coarse particles."""
    ok = pf_df[(pf_df["segmentation_status"] == "success") & (pf_df["class_label"].isin(["fine", "coarse"]))].copy()
    ok = ok.reset_index(drop=True)

    area = ok["mask_area_pixels"].to_numpy(dtype=np.float64)
    diam = ok["equivalent_diameter_pixels"].to_numpy(dtype=np.float64)

    # PSD sieve-stratum weight: assign each particle its pooled diameter-tercile median diameter
    # Represents non-parametric particle-size-distribution binning without using class labels
    q33, q67 = np.percentile(diam, [33.3333, 66.6667])
    bins = np.digitize(diam, [q33, q67])
    tercile_medians = np.array([float(np.median(diam[bins == b])) if np.any(bins == b) else float(np.median(diam)) for b in range(3)])
    w_psd_sieve = tercile_medians[bins]

    # Empirical CDF quantile rank weight in (0, 1]
    ranks = pd.Series(diam).rank(method="average").to_numpy(dtype=np.float64)
    w_psd_rank = ranks / float(len(diam))

    # Parameterized geometry-weighted index B_i
    w_geom, used_refs = compute_ballometric_weights(
        ok,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        shape_col=shape_col,
        normalization=normalization,
        ref_stats=ref_stats,
    )

    weight_cols = {
        "ballometric_count_proportion": np.ones(len(ok), dtype=np.float64),
        "ballometric_equiv_diameter_weighted": diam,
        "ballometric_projected_area_weighted": area,
        "ballometric_psd_sieve_weighted": w_psd_sieve,
        "ballometric_psd_rank_weighted": w_psd_rank,
        "ballometric_geometry_weighted_index": w_geom,
    }

    for col, w in weight_cols.items():
        ok[col] = w

    # Per-image aggregation preserving unique keys and split tags
    is_fine = (ok["class_label"] == "fine").to_numpy()
    is_coarse = (ok["class_label"] == "coarse").to_numpy()

    img_meta = (
        ok.groupby("global_image_key", as_index=False)
        .first()[["global_image_key", "source_split", "source_image_id", "file_name", "base_stem", "is_unique_stem_rep1"]]
    )
    per_image = img_meta.copy()

    pooled_rows: list[dict[str, Any]] = []
    for name in weight_cols:
        ok[f"_fine_{name}"] = np.where(is_fine, ok[name], 0.0)
        ok[f"_coarse_{name}"] = np.where(is_coarse, ok[name], 0.0)
        sums = ok.groupby("global_image_key")[[f"_fine_{name}", f"_coarse_{name}"]].sum().reset_index()
        f_vals = sums[f"_fine_{name}"].to_numpy(dtype=np.float64)
        c_vals = sums[f"_coarse_{name}"].to_numpy(dtype=np.float64)
        denom = f_vals + c_vals
        pct = np.where(denom > 0, 100.0 * f_vals / denom, np.nan)
        per_image = per_image.merge(
            pd.DataFrame(
                {
                    "global_image_key": sums["global_image_key"],
                    f"{name}_fine_sum": f_vals,
                    f"{name}_coarse_sum": c_vals,
                    f"{name}_flc_percent": pct,
                }
            ),
            on="global_image_key",
            how="left",
        )

        tot_f = float(np.sum(ok.loc[is_fine, name]))
        tot_c = float(np.sum(ok.loc[is_coarse, name]))
        valid_pct = per_image[f"{name}_flc_percent"].dropna().to_numpy(dtype=np.float64)
        q25, q50, q75 = np.percentile(valid_pct, [25, 50, 75])
        pooled_rows.append(
            {
                "estimator": name,
                "fine_particle_count": int(np.sum(is_fine)),
                "coarse_particle_count": int(np.sum(is_coarse)),
                "fine_weight_sum": tot_f,
                "coarse_weight_sum": tot_c,
                "pooled_flc_percent": safe_pct(tot_f, tot_f + tot_c),
                "mean_per_image_flc_percent": float(np.mean(valid_pct)),
                "median_per_image_flc_percent": float(q50),
                "std_per_image_flc_percent": float(np.std(valid_pct, ddof=1)),
                "iqr_per_image_flc_percent": float(q75 - q25),
                "min_per_image_flc_percent": float(np.min(valid_pct)),
                "max_per_image_flc_percent": float(np.max(valid_pct)),
                "valid_images": int(len(valid_pct)),
                "parameters": (
                    f"alpha={alpha},beta={beta},gamma={gamma},shape={shape_col},norm={normalization}"
                    if name == "ballometric_geometry_weighted_index"
                    else "non_parametric"
                ),
            }
        )

    info = {
        "psd_tercile_cutoffs_diam_px": [float(q33), float(q67)],
        "psd_tercile_median_diam_px": tercile_medians.tolist(),
        "geometry_reference_medians": used_refs,
        "effective_area_exponent": float(alpha + 0.5 * gamma),
    }
    return pd.DataFrame(pooled_rows), per_image, info


def run_ballometric_sensitivity(
    pf_df: pd.DataFrame,
    config: dict[str, Any],
    baseline_count_flc: float,
    baseline_bbox_flc: float,
    baseline_mask_flc: float,
) -> pd.DataFrame:
    """Sweep alpha, beta, gamma, normalization, and shape descriptors for Ballometric sensitivity."""
    ok = pf_df[(pf_df["segmentation_status"] == "success") & (pf_df["class_label"].isin(["fine", "coarse"]))].copy()
    is_fine = (ok["class_label"] == "fine").to_numpy()
    is_coarse = (ok["class_label"] == "coarse").to_numpy()

    bcfg = config["ballometric"]
    rows: list[dict[str, Any]] = []

    def _record(alpha: float, beta: float, gamma: float, shape_col: str, norm: str, sweep_group: str) -> None:
        w, _ = compute_ballometric_weights(
            ok, alpha=alpha, beta=beta, gamma=gamma, shape_col=shape_col, normalization=norm
        )
        ok["_w"] = w
        ok["_wf"] = np.where(is_fine, w, 0.0)
        ok["_wc"] = np.where(is_coarse, w, 0.0)
        f_sum = float(ok["_wf"].sum())
        c_sum = float(ok["_wc"].sum())
        pooled = safe_pct(f_sum, f_sum + c_sum)

        img_sums = ok.groupby("global_image_key")[["_wf", "_wc"]].sum()
        den = img_sums["_wf"] + img_sums["_wc"]
        img_flc = (100.0 * img_sums["_wf"] / den).dropna().to_numpy(dtype=np.float64)

        rows.append(
            {
                "sweep_group": sweep_group,
                "alpha": float(alpha),
                "beta": float(beta),
                "gamma": float(gamma),
                "effective_area_exponent": float(alpha + 0.5 * gamma),
                "shape_descriptor": shape_col,
                "normalization": norm,
                "pooled_flc_percent": pooled,
                "mean_per_image_flc_percent": float(np.mean(img_flc)),
                "median_per_image_flc_percent": float(np.median(img_flc)),
                "std_per_image_flc_percent": float(np.std(img_flc, ddof=1)),
                "diff_vs_count_flc_pp": float(pooled - baseline_count_flc),
                "diff_vs_bbox_flc_pp": float(pooled - baseline_bbox_flc),
                "diff_vs_mask_union_flc_pp": float(pooled - baseline_mask_flc),
            }
        )

    # 1. Full 3D grid over alpha, beta, gamma (using default solidity + median_ratio_scaled)
    for a in bcfg["alpha_grid"]:
        for b in bcfg["beta_grid"]:
            for g in bcfg["gamma_grid"]:
                _record(a, b, g, bcfg["default_shape_descriptor"], bcfg["default_normalization"], "alpha_beta_gamma_grid")

    # 2. Normalization & shape descriptor sweep at default exponents (alpha=0.5, beta=0.5, gamma=0.5)
    for norm in bcfg["normalization_methods"]:
        for shape_col in bcfg["shape_descriptors"]:
            _record(
                bcfg["default_alpha"],
                bcfg["default_beta"],
                bcfg["default_gamma"],
                shape_col,
                norm,
                "shape_and_normalization_sweep",
            )

    return pd.DataFrame(rows)
