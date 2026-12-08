"""Baseline reproduction, ambiguity sensitivity, deterministic image-level bootstrap CIs, and split robustness."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ballometric_estimator import compute_ballometric_weights, evaluate_ballometric_estimators
from gravimetric_estimator import compute_mass_proxy_weights, evaluate_gravimetric_estimators


def safe_pct(num: float, den: float) -> float:
    return float(100.0 * num / den) if den > 0 else float("nan")


def get_cohort_masks(ie_df: pd.DataFrame, pf_df: pd.DataFrame) -> list[tuple[str, pd.Series, pd.Series]]:
    """Define clean, nested and split-specific evaluation cohorts.

    Gracefully omits rep2 cohort when is_unique_stem_rep2 column is absent
    (e.g. multi-threshold DataFrames from load_all_threshold_caches).
    """
    cohorts: list[tuple[str, pd.Series, pd.Series]] = [
        ("unique_all", ie_df["is_unique_stem_rep1"], pf_df["is_unique_stem_rep1"]),
        ("train_unique_rep1", (ie_df["source_split"] == "train") & ie_df["is_unique_stem_rep1"], (pf_df["source_split"] == "train") & pf_df["is_unique_stem_rep1"]),
    ]
    if "is_unique_stem_rep2" in ie_df.columns and "is_unique_stem_rep2" in pf_df.columns:
        cohorts.append(
            ("train_unique_rep2", (ie_df["source_split"] == "train") & ie_df["is_unique_stem_rep2"], (pf_df["source_split"] == "train") & pf_df["is_unique_stem_rep2"]),
        )
    cohorts.extend([
        ("valid", ie_df["source_split"] == "valid", pf_df["source_split"] == "valid"),
        ("test", ie_df["source_split"] == "test", pf_df["source_split"] == "test"),
        ("train_all_v3", ie_df["source_split"] == "train", pf_df["source_split"] == "train"),
        ("valid_test_v4", ie_df["source_split"].isin(["valid", "test"]), pf_df["source_split"].isin(["valid", "test"])),
        ("combined_all_cached", pd.Series(True, index=ie_df.index), pd.Series(True, index=pf_df.index)),
    ])
    return cohorts


def reproduce_baselines(ie_df: pd.DataFrame, pf_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reproduce M1 (Count), M2 (BBox), M3a (SAM3 union), and M3b (SAM3 instance-sum) across all cohorts."""
    ok = pf_df[pf_df["segmentation_status"] == "success"].copy()
    is_f = ok["class_label"] == "fine"
    is_c = ok["class_label"] == "coarse"

    # Build per-image instance sum columns from particle table
    ok["_f_mask"] = np.where(is_f, ok["mask_area_pixels"], 0.0)
    ok["_c_mask"] = np.where(is_c, ok["mask_area_pixels"], 0.0)
    inst_sums = ok.groupby("global_image_key")[["_f_mask", "_c_mask"]].sum().reset_index()

    per_img = ie_df[
        [
            "global_image_key",
            "source_split",
            "source_image_id",
            "file_name",
            "base_stem",
            "is_unique_stem_rep1",
            "is_unique_stem_rep2",
            "fine_annotation_count",
            "coarse_annotation_count",
            "touching_annotation_count",
            "unsure_annotation_count",
            "fine_bbox_area_pixels",
            "coarse_bbox_area_pixels",
            "touching_bbox_area_pixels",
            "unsure_bbox_area_pixels",
            "fine_mask_union_area_pixels",
            "coarse_mask_union_area_pixels",
            "touching_mask_union_area_pixels",
            "unsure_mask_union_area_pixels",
            "fine_coarse_overlap_pixels_excluded",
            "annotation_count_flc_percent",
            "bbox_area_flc_percent",
            "sam3_mask_area_flc_percent",
            "annotation_uncertainty_adjusted_count_flc_percent",
            "bbox_uncertainty_adjusted_area_flc_percent",
            "sam3_mask_uncertainty_adjusted_area_flc_percent",
        ]
    ].merge(inst_sums, on="global_image_key", how="left")

    per_img = per_img.rename(
        columns={
            "_f_mask": "fine_mask_instance_sum_pixels",
            "_c_mask": "coarse_mask_instance_sum_pixels",
            "annotation_count_flc_percent": "m1_count_flc_percent",
            "bbox_area_flc_percent": "m2_bbox_flc_percent",
            "sam3_mask_area_flc_percent": "m3_mask_union_flc_percent",
        }
    )
    den_inst = per_img["fine_mask_instance_sum_pixels"].fillna(0.0) + per_img["coarse_mask_instance_sum_pixels"].fillna(0.0)
    per_img["m3_mask_instance_flc_percent"] = np.where(
        den_inst > 0, 100.0 * per_img["fine_mask_instance_sum_pixels"].fillna(0.0) / den_inst, np.nan
    )

    rows: list[dict[str, Any]] = []
    specs = [
        ("M1_annotation_count", "fine_annotation_count", "coarse_annotation_count", "m1_count_flc_percent"),
        ("M2_bbox_area", "fine_bbox_area_pixels", "coarse_bbox_area_pixels", "m2_bbox_flc_percent"),
        ("M3a_sam3_mask_union", "fine_mask_union_area_pixels", "coarse_mask_union_area_pixels", "m3_mask_union_flc_percent"),
        ("M3b_sam3_mask_instance_sum", "fine_mask_instance_sum_pixels", "coarse_mask_instance_sum_pixels", "m3_mask_instance_flc_percent"),
    ]

    for cohort_name, ie_mask, _ in get_cohort_masks(per_img, ok):
        sub = per_img[ie_mask]
        for mname, f_col, c_col, pct_col in specs:
            f_sum = float(sub[f_col].fillna(0.0).sum())
            c_sum = float(sub[c_col].fillna(0.0).sum())
            vals = sub[pct_col].dropna().to_numpy(dtype=np.float64)
            q25, q50, q75 = np.percentile(vals, [25, 50, 75])
            rows.append(
                {
                    "cohort": cohort_name,
                    "estimator": mname,
                    "images_total": int(len(sub)),
                    "valid_images": int(len(vals)),
                    "fine_total": f_sum,
                    "coarse_total": c_sum,
                    "pooled_flc_percent": safe_pct(f_sum, f_sum + c_sum),
                    "mean_per_image_flc_percent": float(np.mean(vals)),
                    "median_per_image_flc_percent": float(q50),
                    "std_per_image_flc_percent": float(np.std(vals, ddof=1)),
                    "iqr_per_image_flc_percent": float(q75 - q25),
                    "min_per_image_flc_percent": float(np.min(vals)),
                    "max_per_image_flc_percent": float(np.max(vals)),
                }
            )

    return pd.DataFrame(rows), per_img


def compute_morphological_unsure_affinity(pf_df: pd.DataFrame) -> tuple[np.ndarray, dict[str, Any]]:
    """Exploratory uncalibrated morphological affinity score P_morph(Fine | features) on 'unsure' particles.

    Explicitly NOT a calibrated probability from expert ground truth; measures Euclidean distance
    in standardized (log_area, solidity, circularity, inv_aspect_ratio) feature space to fine vs coarse centroids.
    """
    ok = pf_df[pf_df["segmentation_status"] == "success"].copy()
    feat_cols = ["equivalent_diameter_pixels", "solidity", "circularity", "inv_aspect_ratio"]
    primary = ok[ok["class_label"].isin(["fine", "coarse"])].copy()
    unsure = ok[ok["class_label"] == "unsure"].copy()

    if len(unsure) == 0:
        return np.array([]), {"unsure_count": 0}

    # Standardize using pooled primary feature mean and std
    X_prim = primary[feat_cols].fillna(primary[feat_cols].median()).to_numpy(dtype=np.float64)
    mu = np.mean(X_prim, axis=0)
    sd = np.where(np.std(X_prim, axis=0) > 0, np.std(X_prim, axis=0), 1.0)
    Z_prim = (X_prim - mu) / sd

    is_f = (primary["class_label"] == "fine").to_numpy()
    c_fine = np.mean(Z_prim[is_f], axis=0)
    c_coarse = np.mean(Z_prim[~is_f], axis=0)

    X_uns = unsure[feat_cols].fillna(primary[feat_cols].median()).to_numpy(dtype=np.float64)
    Z_uns = (X_uns - mu) / sd
    d_fine = np.sum((Z_uns - c_fine) ** 2, axis=1)
    d_coarse = np.sum((Z_uns - c_coarse) ** 2, axis=1)
    # Softmax distance ratio -> exploratory affinity in (0, 1)
    logits = -0.5 * (d_fine - d_coarse)
    p_fine = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))

    return p_fine, {
        "unsure_count": int(len(unsure)),
        "mean_morphological_affinity_fine": float(np.mean(p_fine)),
        "median_morphological_affinity_fine": float(np.median(p_fine)),
        "fraction_closer_to_fine_centroid": float(np.mean(p_fine >= 0.5)),
        "features_used": feat_cols,
        "calibration_status": "UNLABELLED_EXPLORATORY_MORPHOLOGICAL_SIMILARITY_ONLY",
    }


def run_ambiguity_analysis(
    pf_unique: pd.DataFrame,
    ie_unique: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Evaluate ambiguous-label sensitivity across Baselines, Ballometric, and Gravimetric estimators."""
    ok = pf_unique[pf_unique["segmentation_status"] == "success"].copy().reset_index(drop=True)
    p_morph_unsure, morph_summary = compute_morphological_unsure_affinity(ok)

    # Precompute particle weights for every estimator on ALL 4 classes (including touching + unsure)
    bcfg = config["ballometric"]
    gcfg = config["gravimetric"]
    area_ref = float(ok.loc[ok["class_label"].isin(["fine", "coarse"]), "mask_area_pixels"].median())
    diam_ref = float(ok.loc[ok["class_label"].isin(["fine", "coarse"]), "equivalent_diameter_pixels"].median())
    sol_ref = float(ok.loc[ok["class_label"].isin(["fine", "coarse"]), "solidity"].median())

    w_ball_geom, _ = compute_ballometric_weights(
        ok,
        alpha=bcfg["default_alpha"],
        beta=bcfg["default_beta"],
        gamma=bcfg["default_gamma"],
        shape_col=bcfg["default_shape_descriptor"],
        normalization=bcfg["default_normalization"],
        ref_stats={"area_median": area_ref, "diam_median": diam_ref, "solidity_median": sol_ref},
    )
    w_grav_a10 = compute_mass_proxy_weights(ok, alpha=1.0, beta=0.0, area_ref=area_ref)
    w_grav_a15 = compute_mass_proxy_weights(ok, alpha=1.5, beta=0.0, area_ref=area_ref)
    w_grav_b2 = compute_mass_proxy_weights(ok, alpha=1.0, beta=0.5, shape_col="solidity", area_ref=area_ref)

    particle_estimators = {
        "M1_annotation_count": np.ones(len(ok), dtype=np.float64),
        "M2_bbox_area_clipped": ok["bbox_area_pixels"].to_numpy(dtype=np.float64),
        "M3b_sam3_mask_instance": ok["mask_area_pixels"].to_numpy(dtype=np.float64),
        "Ballometric_A3_2_equiv_diam": ok["equivalent_diameter_pixels"].to_numpy(dtype=np.float64),
        "Ballometric_A3_5_geometry_index": w_ball_geom,
        "Gravimetric_B1_planar_a10": w_grav_a10,
        "Gravimetric_B1_allometric_a15": w_grav_a15,
        "Gravimetric_B2_shape_solidity": w_grav_b2,
    }

    is_fine = (ok["class_label"] == "fine").to_numpy()
    is_coarse = (ok["class_label"] == "coarse").to_numpy()
    is_unsure = (ok["class_label"] == "unsure").to_numpy()
    is_touching = (ok["class_label"] == "touching").to_numpy()

    scenarios = [
        ("strategy1_exclude_ambiguous_primary", "exclude", None, None),
        ("strategy3_conservative_lower_bound", "fixed", 0.0, 0.0),
        ("strategy2_fractional_u025_t000", "fixed", 0.25, 0.0),
        ("strategy2_fractional_u050_t000_v3v4_default", "fixed", 0.50, 0.0),
        ("strategy2_fractional_u050_t050", "fixed", 0.50, 0.50),
        ("strategy2_fractional_u075_t050", "fixed", 0.75, 0.50),
        ("strategy2_exploratory_morph_unsure_t050", "morph", None, 0.50),
        ("strategy3_conservative_upper_bound", "fixed", 1.0, 1.0),
    ]

    rows: list[dict[str, Any]] = []
    # Also compute M3a union-area ambiguity scenarios directly from ie_unique class unions
    f_u = float(ie_unique["fine_mask_union_area_pixels"].sum())
    c_u = float(ie_unique["coarse_mask_union_area_pixels"].sum())
    u_u = float(ie_unique["unsure_mask_union_area_pixels"].sum())
    t_u = float(ie_unique["touching_mask_union_area_pixels"].sum())

    for scen_name, mode, p_u, p_t in scenarios:
        if mode == "exclude":
            rows.append(
                {
                    "estimator": "M3a_sam3_mask_union",
                    "scenario": scen_name,
                    "p_fine_unsure": np.nan,
                    "p_fine_touching": np.nan,
                    "fine_adjusted_total": f_u,
                    "coarse_adjusted_total": c_u,
                    "pooled_flc_percent": safe_pct(f_u, f_u + c_u),
                }
            )
        elif mode == "fixed":
            fa = f_u + p_u * u_u + p_t * t_u
            ca = c_u + (1.0 - p_u) * u_u + (1.0 - p_t) * t_u
            rows.append(
                {
                    "estimator": "M3a_sam3_mask_union",
                    "scenario": scen_name,
                    "p_fine_unsure": p_u,
                    "p_fine_touching": p_t,
                    "fine_adjusted_total": fa,
                    "coarse_adjusted_total": ca,
                    "pooled_flc_percent": safe_pct(fa, fa + ca),
                }
            )

        for est_name, w in particle_estimators.items():
            wf = float(np.sum(w[is_fine]))
            wc = float(np.sum(w[is_coarse]))
            if mode == "exclude":
                fa, ca = wf, wc
                pu_rep, pt_rep = np.nan, np.nan
            elif mode == "fixed":
                wu = float(np.sum(w[is_unsure]))
                wt = float(np.sum(w[is_touching]))
                fa = wf + p_u * wu + p_t * wt
                ca = wc + (1.0 - p_u) * wu + (1.0 - p_t) * wt
                pu_rep, pt_rep = p_u, p_t
            else:
                # Particle-specific exploratory affinity score
                wu_f = float(np.sum(w[is_unsure] * p_morph_unsure))
                wu_c = float(np.sum(w[is_unsure] * (1.0 - p_morph_unsure)))
                wt = float(np.sum(w[is_touching]))
                fa = wf + wu_f + p_t * wt
                ca = wc + wu_c + (1.0 - p_t) * wt
                pu_rep = float(np.mean(p_morph_unsure)) if len(p_morph_unsure) else np.nan
                pt_rep = p_t

            rows.append(
                {
                    "estimator": est_name,
                    "scenario": scen_name,
                    "p_fine_unsure": pu_rep,
                    "p_fine_touching": pt_rep,
                    "fine_adjusted_total": fa,
                    "coarse_adjusted_total": ca,
                    "pooled_flc_percent": safe_pct(fa, fa + ca),
                }
            )

    amb_df = pd.DataFrame(rows)
    # Add delta relative to Strategy 1 Exclude Primary
    prim_map = amb_df[amb_df["scenario"] == "strategy1_exclude_ambiguous_primary"].set_index("estimator")["pooled_flc_percent"].to_dict()
    amb_df["delta_vs_primary_pp"] = amb_df.apply(lambda r: r["pooled_flc_percent"] - prim_map[r["estimator"]], axis=1)
    return amb_df, morph_summary


def compute_bootstrap_ci(
    per_image_df: pd.DataFrame,
    estimator_specs: list[tuple[str, str, str, str]],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute vectorized unique-image-level bootstrap 95% CIs for pooled, mean, and median per-image FLC.

    `estimator_specs` items: (estimator_name, fine_col, coarse_col, per_image_pct_col).
    """
    rng = np.random.default_rng(seed)
    n_img = len(per_image_df)
    idx_matrix = rng.integers(0, n_img, size=(n_boot, n_img))

    ci_rows: list[dict[str, Any]] = []
    per_img_rows: list[dict[str, Any]] = []

    for est_name, f_col, c_col, pct_col in estimator_specs:
        f_arr = per_image_df[f_col].fillna(0.0).to_numpy(dtype=np.float64)
        c_arr = per_image_df[c_col].fillna(0.0).to_numpy(dtype=np.float64)
        pct_arr = per_image_df[pct_col].to_numpy(dtype=np.float64)
        valid_mask = ~np.isnan(pct_arr)
        valid_pct = pct_arr[valid_mask]

        # Observed point estimates
        tot_f = float(np.sum(f_arr))
        tot_c = float(np.sum(c_arr))
        pooled_obs = safe_pct(tot_f, tot_f + tot_c)
        q25, q50, q75 = np.percentile(valid_pct, [25, 50, 75])
        mean_obs = float(np.mean(valid_pct))
        sd_obs = float(np.std(valid_pct, ddof=1))

        # Vectorized image-cluster bootstrap in chunks to keep RAM tiny
        boot_pooled = np.empty(n_boot, dtype=np.float64)
        boot_mean = np.empty(n_boot, dtype=np.float64)
        boot_median = np.empty(n_boot, dtype=np.float64)

        chunk = 250
        for s in range(0, n_boot, chunk):
            e = min(s + chunk, n_boot)
            b_idx = idx_matrix[s:e]
            bf = np.sum(f_arr[b_idx], axis=1)
            bc = np.sum(c_arr[b_idx], axis=1)
            boot_pooled[s:e] = 100.0 * bf / (bf + bc)

            bpct = pct_arr[b_idx]
            boot_mean[s:e] = np.nanmean(bpct, axis=1)
            boot_median[s:e] = np.nanmedian(bpct, axis=1)

        p_lo, p_hi = np.percentile(boot_pooled, [2.5, 97.5])
        m_lo, m_hi = np.percentile(boot_mean, [2.5, 97.5])
        med_lo, med_hi = np.percentile(boot_median, [2.5, 97.5])

        ci_rows.append(
            {
                "estimator": est_name,
                "n_unique_images": int(n_img),
                "valid_images": int(len(valid_pct)),
                "bootstrap_iterations": int(n_boot),
                "bootstrap_seed": int(seed),
                "pooled_flc_percent": pooled_obs,
                "pooled_ci95_low": float(p_lo),
                "pooled_ci95_high": float(p_hi),
                "pooled_ci95_width_pp": float(p_hi - p_lo),
                "mean_per_image_flc_percent": mean_obs,
                "mean_ci95_low": float(m_lo),
                "mean_ci95_high": float(m_hi),
                "median_per_image_flc_percent": float(q50),
                "median_ci95_low": float(med_lo),
                "median_ci95_high": float(med_hi),
                "std_per_image_flc_percent": sd_obs,
                "iqr_per_image_flc_percent": float(q75 - q25),
            }
        )
        per_img_rows.append(
            {
                "estimator": est_name,
                "valid_images": int(len(valid_pct)),
                "pooled_flc_percent": pooled_obs,
                "mean_per_image_flc_percent": mean_obs,
                "median_per_image_flc_percent": float(q50),
                "pooled_minus_mean_pp": float(pooled_obs - mean_obs),
                "std_per_image_flc_percent": sd_obs,
                "q25_per_image_flc_percent": float(q25),
                "q75_per_image_flc_percent": float(q75),
                "iqr_per_image_flc_percent": float(q75 - q25),
                "min_per_image_flc_percent": float(np.min(valid_pct)),
                "max_per_image_flc_percent": float(np.max(valid_pct)),
            }
        )

    return pd.DataFrame(ci_rows), pd.DataFrame(per_img_rows)


def compute_morphometric_tests(pf_unique: pd.DataFrame) -> pd.DataFrame:
    """Two-sample statistical tests comparing Fine vs Coarse particle distributions."""
    ok = pf_unique[(pf_unique["segmentation_status"] == "success") & (pf_unique["class_label"].isin(["fine", "coarse"]))]
    metrics = [
        "mask_area_pixels",
        "equivalent_diameter_pixels",
        "perimeter_pixels",
        "convex_hull_area_pixels",
        "aspect_ratio",
        "solidity",
        "extent_fill_ratio",
        "circularity",
        "compactness_schwartzberg",
    ]
    rows: list[dict[str, Any]] = []
    for m in metrics:
        f_vals = ok.loc[ok["class_label"] == "fine", m].dropna().to_numpy(dtype=np.float64)
        c_vals = ok.loc[ok["class_label"] == "coarse", m].dropna().to_numpy(dtype=np.float64)
        u_stat, mw_p = stats.mannwhitneyu(f_vals, c_vals, alternative="two-sided")
        ks_stat, ks_p = stats.ks_2samp(f_vals, c_vals)
        # Cliff's delta = 2*U / (n1*n2) - 1 (negative means fine < coarse)
        cliffs_delta = (2.0 * float(u_stat)) / (float(len(f_vals)) * float(len(c_vals))) - 1.0
        rows.append(
            {
                "metric": m,
                "n_fine": int(len(f_vals)),
                "n_coarse": int(len(c_vals)),
                "fine_median": float(np.median(f_vals)),
                "coarse_median": float(np.median(c_vals)),
                "fine_to_coarse_median_ratio": float(np.median(f_vals) / np.median(c_vals)),
                "mann_whitney_u": float(u_stat),
                "mann_whitney_p": float(mw_p),
                "ks_statistic": float(ks_stat),
                "ks_p": float(ks_p),
                "cliffs_delta": float(cliffs_delta),
            }
        )
    return pd.DataFrame(rows)


def compute_split_and_threshold_robustness(
    all_ie_thresh: pd.DataFrame,
    all_pf_thresh: pd.DataFrame,
    config: dict[str, Any],
) -> pd.DataFrame:
    """Evaluate split consistency (train_unique, rep2, valid, test) and mask threshold robustness (0.3-0.7)."""
    rows: list[dict[str, Any]] = []
    bcfg = config["ballometric"]

    # 1. Cross-split consistency at baseline threshold 0.5
    ie05 = all_ie_thresh[all_ie_thresh["mask_threshold"] == 0.5]
    pf05 = all_pf_thresh[all_pf_thresh["mask_threshold"] == 0.5]
    for cohort_name, ie_mask, pf_mask in get_cohort_masks(ie05, pf05):
        ie_sub = ie05[ie_mask]
        pf_sub = pf05[pf_mask]
        _, _, _ = None, None, None
        # Count, BBox, Mask Union
        f_cnt, c_cnt = float(ie_sub["fine_annotation_count"].sum()), float(ie_sub["coarse_annotation_count"].sum())
        f_bb, c_bb = float(ie_sub["fine_bbox_area_pixels"].sum()), float(ie_sub["coarse_bbox_area_pixels"].sum())
        f_mu, c_mu = float(ie_sub["fine_mask_union_area_pixels"].sum()), float(ie_sub["coarse_mask_union_area_pixels"].sum())

        b_sum, _, _ = evaluate_ballometric_estimators(
            pf_sub,
            alpha=bcfg["default_alpha"],
            beta=bcfg["default_beta"],
            gamma=bcfg["default_gamma"],
            shape_col=bcfg["default_shape_descriptor"],
            normalization=bcfg["default_normalization"],
        )
        g_out = evaluate_gravimetric_estimators(pf_sub, config, safe_pct(f_cnt, f_cnt + c_cnt), safe_pct(f_bb, f_bb + c_bb), safe_pct(f_mu, f_mu + c_mu))
        g_sum = g_out["gravimetric_results"]

        rec = {
            "analysis_type": "cross_split_cohort",
            "cohort_or_threshold": cohort_name,
            "n_images": int(len(ie_sub)),
            "m1_count_pooled": safe_pct(f_cnt, f_cnt + c_cnt),
            "m2_bbox_pooled": safe_pct(f_bb, f_bb + c_bb),
            "m3a_mask_union_pooled": safe_pct(f_mu, f_mu + c_mu),
            "ballometric_equiv_diam_pooled": float(b_sum.loc[b_sum["estimator"] == "ballometric_equiv_diameter_weighted", "pooled_flc_percent"].iloc[0]),
            "ballometric_psd_sieve_pooled": float(b_sum.loc[b_sum["estimator"] == "ballometric_psd_sieve_weighted", "pooled_flc_percent"].iloc[0]),
            "ballometric_geom_index_pooled": float(b_sum.loc[b_sum["estimator"] == "ballometric_geometry_weighted_index", "pooled_flc_percent"].iloc[0]),
            "gravimetric_b1_planar_a10_pooled": float(g_sum.loc[g_sum["estimator"] == "gravimetric_b1_planar_a10", "pooled_flc_percent"].iloc[0]),
            "gravimetric_b1_allometric_a15_pooled": float(g_sum.loc[g_sum["estimator"] == "gravimetric_b1_allometric_a15", "pooled_flc_percent"].iloc[0]),
            "gravimetric_b2_shape_solidity_pooled": float(g_sum.loc[g_sum["estimator"] == "gravimetric_b2_shape_solidity_a10_b05", "pooled_flc_percent"].iloc[0]),
        }
        rows.append(rec)

    # 2. Mask threshold sweep (0.3-0.7) on unique_all cohort
    for t in config["execution"]["all_mask_thresholds"]:
        ie_t = all_ie_thresh[(all_ie_thresh["mask_threshold"] == t) & all_ie_thresh["is_unique_stem_rep1"]]
        pf_t = all_pf_thresh[(all_pf_thresh["mask_threshold"] == t) & all_pf_thresh["is_unique_stem_rep1"]]
        f_cnt, c_cnt = float(ie_t["fine_annotation_count"].sum()), float(ie_t["coarse_annotation_count"].sum())
        f_bb, c_bb = float(ie_t["fine_bbox_area_pixels"].sum()), float(ie_t["coarse_bbox_area_pixels"].sum())
        f_mu, c_mu = float(ie_t["fine_mask_union_area_pixels"].sum()), float(ie_t["coarse_mask_union_area_pixels"].sum())

        b_sum, _, _ = evaluate_ballometric_estimators(
            pf_t,
            alpha=bcfg["default_alpha"],
            beta=bcfg["default_beta"],
            gamma=bcfg["default_gamma"],
            shape_col=bcfg["default_shape_descriptor"],
            normalization=bcfg["default_normalization"],
        )
        g_out = evaluate_gravimetric_estimators(pf_t, config, safe_pct(f_cnt, f_cnt + c_cnt), safe_pct(f_bb, f_bb + c_bb), safe_pct(f_mu, f_mu + c_mu))
        g_sum = g_out["gravimetric_results"]

        rows.append(
            {
                "analysis_type": "sam3_threshold_sweep_unique_all",
                "cohort_or_threshold": f"threshold_{t:.1f}",
                "n_images": int(len(ie_t)),
                "m1_count_pooled": safe_pct(f_cnt, f_cnt + c_cnt),
                "m2_bbox_pooled": safe_pct(f_bb, f_bb + c_bb),
                "m3a_mask_union_pooled": safe_pct(f_mu, f_mu + c_mu),
                "ballometric_equiv_diam_pooled": float(b_sum.loc[b_sum["estimator"] == "ballometric_equiv_diameter_weighted", "pooled_flc_percent"].iloc[0]),
                "ballometric_psd_sieve_pooled": float(b_sum.loc[b_sum["estimator"] == "ballometric_psd_sieve_weighted", "pooled_flc_percent"].iloc[0]),
                "ballometric_geom_index_pooled": float(b_sum.loc[b_sum["estimator"] == "ballometric_geometry_weighted_index", "pooled_flc_percent"].iloc[0]),
                "gravimetric_b1_planar_a10_pooled": float(g_sum.loc[g_sum["estimator"] == "gravimetric_b1_planar_a10", "pooled_flc_percent"].iloc[0]),
                "gravimetric_b1_allometric_a15_pooled": float(g_sum.loc[g_sum["estimator"] == "gravimetric_b1_allometric_a15", "pooled_flc_percent"].iloc[0]),
                "gravimetric_b2_shape_solidity_pooled": float(g_sum.loc[g_sum["estimator"] == "gravimetric_b2_shape_solidity_a10_b05", "pooled_flc_percent"].iloc[0]),
            }
        )

    return pd.DataFrame(rows)
