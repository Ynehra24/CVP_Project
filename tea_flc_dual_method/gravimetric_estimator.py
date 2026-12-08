"""Method B: Gravimetric-inspired mass-proxy FLC estimation (area power-law, shape-corrected, effective-thickness)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def safe_pct(num: float, den: float) -> float:
    return float(100.0 * num / den) if den > 0 else float("nan")


def compute_mass_proxy_weights(
    df: pd.DataFrame,
    *,
    alpha: float = 1.0,
    beta: float = 0.0,
    shape_col: str | None = None,
    k_fine: float = 1.0,
    k_coarse: float = 1.0,
    area_ref: float | None = None,
) -> np.ndarray:
    """Compute particle mass proxy: M_i = k_class * (A_i / A_ref)^alpha * Shape_i^beta."""
    area = df["mask_area_pixels"].to_numpy(dtype=np.float64)
    ref = float(np.median(area)) if area_ref is None else float(area_ref)
    a_scaled = np.clip(area / (ref if ref > 0 else 1.0), 1e-6, None)

    is_fine = (df["class_label"] == "fine").to_numpy()
    k = np.where(is_fine, float(k_fine), float(k_coarse))

    if shape_col is not None and beta != 0.0:
        s_raw = df[shape_col].fillna(df[shape_col].median()).to_numpy(dtype=np.float64)
        s_pos = np.clip(s_raw, 1e-4, None)
        shape_term = s_pos**beta
    else:
        shape_term = 1.0

    return k * (a_scaled**alpha) * shape_term


def _evaluate_single_mass_model(
    ok: pd.DataFrame,
    model_name: str,
    family: str,
    weights: np.ndarray,
    notes: str,
) -> tuple[dict[str, Any], pd.DataFrame]:
    is_fine = (ok["class_label"] == "fine").to_numpy()
    is_coarse = (ok["class_label"] == "coarse").to_numpy()

    tmp = ok[["global_image_key"]].copy()
    tmp["_wf"] = np.where(is_fine, weights, 0.0)
    tmp["_wc"] = np.where(is_coarse, weights, 0.0)

    tot_f = float(tmp["_wf"].sum())
    tot_c = float(tmp["_wc"].sum())
    pooled = safe_pct(tot_f, tot_f + tot_c)

    img_sums = tmp.groupby("global_image_key")[["_wf", "_wc"]].sum().reset_index()
    den = img_sums["_wf"].to_numpy(dtype=np.float64) + img_sums["_wc"].to_numpy(dtype=np.float64)
    f_arr = img_sums["_wf"].to_numpy(dtype=np.float64)
    img_flc = np.where(den > 0, 100.0 * f_arr / den, np.nan)
    valid_flc = img_flc[~np.isnan(img_flc)]
    q25, q50, q75 = np.percentile(valid_flc, [25, 50, 75])

    summary = {
        "estimator": model_name,
        "model_family": family,
        "fine_particle_count": int(np.sum(is_fine)),
        "coarse_particle_count": int(np.sum(is_coarse)),
        "estimated_fine_mass_units": tot_f,
        "estimated_coarse_mass_units": tot_c,
        "pooled_flc_percent": pooled,
        "mean_per_image_flc_percent": float(np.mean(valid_flc)),
        "median_per_image_flc_percent": float(q50),
        "std_per_image_flc_percent": float(np.std(valid_flc, ddof=1)),
        "iqr_per_image_flc_percent": float(q75 - q25),
        "min_per_image_flc_percent": float(np.min(valid_flc)),
        "max_per_image_flc_percent": float(np.max(valid_flc)),
        "valid_images": int(len(valid_flc)),
        "assumptions_and_parameters": notes,
    }
    img_out = pd.DataFrame(
        {
            "global_image_key": img_sums["global_image_key"],
            f"{model_name}_fine_mass": f_arr,
            f"{model_name}_coarse_mass": img_sums["_wc"].to_numpy(dtype=np.float64),
            f"{model_name}_flc_percent": img_flc,
        }
    )
    return summary, img_out


def evaluate_gravimetric_estimators(
    pf_df: pd.DataFrame,
    config: dict[str, Any],
    baseline_count_flc: float,
    baseline_bbox_flc: float,
    baseline_mask_flc: float,
) -> dict[str, Any]:
    """Run B1, B2, B3 gravimetric-inspired mass-proxy models and all required sensitivity sweeps."""
    ok = pf_df[(pf_df["segmentation_status"] == "success") & (pf_df["class_label"].isin(["fine", "coarse"]))].copy()
    ok = ok.reset_index(drop=True)
    area_ref = float(ok["mask_area_pixels"].median())
    gcfg = config["gravimetric"]

    per_image = (
        ok.groupby("global_image_key", as_index=False)
        .first()[["global_image_key", "source_split", "source_image_id", "file_name", "base_stem", "is_unique_stem_rep1"]]
    )

    # Canonical representative models across B1, B2, B3
    canonical_specs = [
        ("gravimetric_b1_planar_a10", "B1_projected_area_power", 1.0, 0.0, None, 1.0, 1.0, "alpha=1.0, k_fine=k_coarse=1.0 (planar mass hypothesis)"),
        ("gravimetric_b1_allometric_a15", "B1_projected_area_power", 1.5, 0.0, None, 1.0, 1.0, "alpha=1.5, k_fine=k_coarse=1.0 (isometric 3D volume scaling M ~ A^1.5)"),
        ("gravimetric_b2_shape_solidity_a10_b05", "B2_shape_corrected", 1.0, 0.5, "solidity", 1.0, 1.0, "alpha=1.0, beta=0.5, shape=solidity, k_fine=k_coarse=1.0"),
        ("gravimetric_b2_shape_solidity_a15_b05", "B2_shape_corrected", 1.5, 0.5, "solidity", 1.0, 1.0, "alpha=1.5, beta=0.5, shape=solidity, k_fine=k_coarse=1.0"),
        ("gravimetric_b2_shape_inv_ar_a10_b05", "B2_shape_corrected", 1.0, 0.5, "inv_aspect_ratio", 1.0, 1.0, "alpha=1.0, beta=0.5, shape=1/aspect_ratio, k_fine=k_coarse=1.0"),
        ("gravimetric_b3_thickness_r075", "B3_effective_thickness", 1.0, 0.0, None, 0.75, 1.0, "r=(rho_fine*t_fine)/(rho_coarse*t_coarse)=0.75, alpha=1.0"),
        ("gravimetric_b3_thickness_r100", "B3_effective_thickness", 1.0, 0.0, None, 1.00, 1.0, "r=(rho_fine*t_fine)/(rho_coarse*t_coarse)=1.00, alpha=1.0"),
        ("gravimetric_b3_thickness_r125", "B3_effective_thickness", 1.0, 0.0, None, 1.25, 1.0, "r=(rho_fine*t_fine)/(rho_coarse*t_coarse)=1.25, alpha=1.0"),
    ]

    summary_rows: list[dict[str, Any]] = []
    for name, fam, a, b, scol, kf, kc, notes in canonical_specs:
        w = compute_mass_proxy_weights(ok, alpha=a, beta=b, shape_col=scol, k_fine=kf, k_coarse=kc, area_ref=area_ref)
        row_sum, img_df = _evaluate_single_mass_model(ok, name, fam, w, notes)
        row_sum["diff_vs_count_flc_pp"] = float(row_sum["pooled_flc_percent"] - baseline_count_flc)
        row_sum["diff_vs_bbox_flc_pp"] = float(row_sum["pooled_flc_percent"] - baseline_bbox_flc)
        row_sum["diff_vs_mask_union_flc_pp"] = float(row_sum["pooled_flc_percent"] - baseline_mask_flc)
        summary_rows.append(row_sum)
        per_image = per_image.merge(img_df, on="global_image_key", how="left")

    # Parameter sweeps:
    # 1) Power-law alpha sweep across B1 & B2 (area-only vs solidity-corrected vs compact-corrected vs effective-thickness)
    power_rows: list[dict[str, Any]] = []
    for a in gcfg["alpha_grid"]:
        for model_tag, scol, b, r_val in (
            ("B1_area_only_r10", None, 0.0, 1.0),
            ("B2_solidity_b05_r10", "solidity", 0.5, 1.0),
            ("B2_compactness_b05_r10", "compactness_schwartzberg", 0.5, 1.0),
            ("B3_thickness_r075", None, 0.0, 0.75),
            ("B3_thickness_r125", None, 0.0, 1.25),
        ):
            w = compute_mass_proxy_weights(ok, alpha=a, beta=b, shape_col=scol, k_fine=r_val, k_coarse=1.0, area_ref=area_ref)
            s_row, _ = _evaluate_single_mass_model(ok, f"{model_tag}_a{a}", model_tag, w, "")
            power_rows.append(
                {
                    "model_variant": model_tag,
                    "alpha": float(a),
                    "beta": float(b),
                    "shape_descriptor": scol if scol else "none",
                    "k_fine_to_coarse_ratio": float(r_val),
                    "pooled_flc_percent": s_row["pooled_flc_percent"],
                    "mean_per_image_flc_percent": s_row["mean_per_image_flc_percent"],
                    "median_per_image_flc_percent": s_row["median_per_image_flc_percent"],
                    "std_per_image_flc_percent": s_row["std_per_image_flc_percent"],
                    "diff_vs_mask_union_flc_pp": float(s_row["pooled_flc_percent"] - baseline_mask_flc),
                }
            )

    # 2) Effective-thickness ratio r sweep (and 2D grid with alpha)
    thick_rows: list[dict[str, Any]] = []
    for r_val in gcfg["thickness_ratio_grid"]:
        for a in gcfg["alpha_grid"]:
            w = compute_mass_proxy_weights(ok, alpha=a, beta=0.0, shape_col=None, k_fine=r_val, k_coarse=1.0, area_ref=area_ref)
            s_row, _ = _evaluate_single_mass_model(ok, f"thickness_r{r_val}_a{a}", "B3_effective_thickness", w, "")
            thick_rows.append(
                {
                    "thickness_density_ratio_r": float(r_val),
                    "alpha": float(a),
                    "pooled_flc_percent": s_row["pooled_flc_percent"],
                    "mean_per_image_flc_percent": s_row["mean_per_image_flc_percent"],
                    "median_per_image_flc_percent": s_row["median_per_image_flc_percent"],
                    "std_per_image_flc_percent": s_row["std_per_image_flc_percent"],
                    "diff_vs_count_flc_pp": float(s_row["pooled_flc_percent"] - baseline_count_flc),
                    "diff_vs_mask_union_flc_pp": float(s_row["pooled_flc_percent"] - baseline_mask_flc),
                }
            )

    # 3) Shape-correction sweep across B2 shape factors and beta exponents
    shape_rows: list[dict[str, Any]] = []
    for scol in gcfg["shape_descriptors"]:
        for b in gcfg["shape_beta_grid"]:
            for a in (1.0, 1.5):
                w = compute_mass_proxy_weights(ok, alpha=a, beta=b, shape_col=scol, k_fine=1.0, k_coarse=1.0, area_ref=area_ref)
                s_row, _ = _evaluate_single_mass_model(ok, f"shape_{scol}_a{a}_b{b}", "B2_shape_corrected", w, "")
                shape_rows.append(
                    {
                        "shape_descriptor": scol,
                        "alpha": float(a),
                        "beta": float(b),
                        "pooled_flc_percent": s_row["pooled_flc_percent"],
                        "mean_per_image_flc_percent": s_row["mean_per_image_flc_percent"],
                        "median_per_image_flc_percent": s_row["median_per_image_flc_percent"],
                        "std_per_image_flc_percent": s_row["std_per_image_flc_percent"],
                        "diff_vs_b1_same_alpha_pp": float(
                            s_row["pooled_flc_percent"]
                            - next(x["pooled_flc_percent"] for x in power_rows if x["model_variant"] == "B1_area_only_r10" and x["alpha"] == a)
                        ),
                    }
                )

    return {
        "gravimetric_results": pd.DataFrame(summary_rows),
        "gravimetric_per_image": per_image,
        "mass_proxy_parameters": pd.DataFrame(power_rows),
        "thickness_sensitivity": pd.DataFrame(thick_rows),
        "shape_correction_results": pd.DataFrame(shape_rows),
        "area_reference_median_px": area_ref,
    }
