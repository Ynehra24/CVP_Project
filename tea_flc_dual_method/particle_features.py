"""Source dataset audit, SAM3 cache reconciliation, deduplication, and particle geometry extraction."""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from PIL import Image


PRIMARY_CLASSES = ("fine", "coarse")
AMBIGUOUS_CLASSES = ("touching", "unsure")
ALL_CLASSES = ("fine", "coarse", "touching", "unsure")
_ROBOFLOW_HASH_RE = re.compile(r"\.rf\.[0-9a-fA-F]+(\.[^.]+)$")


def roboflow_base_stem(file_name: str) -> str:
    """Strip Roboflow `.rf.<hash>` suffix while retaining original stem + extension."""
    name = Path(str(file_name)).name
    return _ROBOFLOW_HASH_RE.sub(r"\1", name)


def audit_coco_dataset(dataset_root: Path) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Inspect all COCO JSON splits directly and verify zero cross-split leakage."""
    dataset_root = Path(dataset_root)
    split_summaries: dict[str, Any] = {}
    ann_rows: list[dict[str, Any]] = []
    image_rows: list[dict[str, Any]] = []
    stems_by_split: dict[str, set[str]] = {}

    for split in ("train", "valid", "test"):
        ann_path = dataset_root / split / "_annotations.coco.json"
        if not ann_path.is_file():
            raise FileNotFoundError(f"Missing COCO annotation file: {ann_path}")
        with ann_path.open("r", encoding="utf-8") as fh:
            coco = json.load(fh)

        cats = {int(c["id"]): str(c["name"]).strip().lower() for c in coco["categories"]}
        imgs = coco["images"]
        anns = coco["annotations"]

        ann_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
        cat_counts: Counter = Counter()
        bbox_areas: Counter = Counter()
        segmentation_nonempty = 0

        for a in anns:
            cid = int(a.get("category_id", -1))
            cname = cats.get(cid, f"unknown_{cid}")
            cat_counts[cname] += 1
            bx = a.get("bbox", [0, 0, 0, 0])
            b_area = float(bx[2]) * float(bx[3]) if len(bx) >= 4 else 0.0
            bbox_areas[cname] += b_area
            if a.get("segmentation"):
                segmentation_nonempty += 1
            ann_by_img[int(a["image_id"])].append(a)

        stems = []
        zero_ann_images = 0
        no_primary_images = 0
        for img in sorted(imgs, key=lambda x: int(x["id"])):
            iid = int(img["id"])
            fn = str(img["file_name"])
            st = roboflow_base_stem(fn)
            stems.append(st)
            img_anns = ann_by_img.get(iid, [])
            img_cats = Counter(cats.get(int(a["category_id"]), "unknown") for a in img_anns)
            if len(img_anns) == 0:
                zero_ann_images += 1
            if (img_cats["fine"] + img_cats["coarse"]) == 0:
                no_primary_images += 1
            image_rows.append(
                {
                    "split": split,
                    "source_image_id": iid,
                    "file_name": fn,
                    "base_stem": st,
                    "width": int(img.get("width", 0)),
                    "height": int(img.get("height", 0)),
                    "total_annotations": len(img_anns),
                    "fine_count": img_cats["fine"],
                    "coarse_count": img_cats["coarse"],
                    "touching_count": img_cats["touching"],
                    "unsure_count": img_cats["unsure"],
                }
            )

        stems_by_split[split] = set(stems)
        split_summaries[split] = {
            "image_count": len(imgs),
            "unique_base_stems": len(set(stems)),
            "duplication_factor": float(len(imgs) / len(set(stems))) if stems else 0.0,
            "annotation_count": len(anns),
            "annotations_with_coco_polygon": segmentation_nonempty,
            "zero_annotation_images": zero_ann_images,
            "zero_primary_annotation_images": no_primary_images,
            "class_counts": {c: int(cat_counts[c]) for c in ALL_CLASSES},
            "bbox_area_sum_pixels": {c: float(bbox_areas[c]) for c in ALL_CLASSES},
        }
        for cname in ALL_CLASSES:
            ann_rows.append(
                {
                    "split": split,
                    "class_label": cname,
                    "annotation_count": int(cat_counts[cname]),
                    "bbox_area_sum_pixels": float(bbox_areas[cname]),
                    "mean_bbox_area_pixels": float(bbox_areas[cname] / cat_counts[cname])
                    if cat_counts[cname] > 0
                    else np.nan,
                }
            )

    leakage = {
        "train_valid_stem_overlap": len(stems_by_split["train"] & stems_by_split["valid"]),
        "train_test_stem_overlap": len(stems_by_split["train"] & stems_by_split["test"]),
        "valid_test_stem_overlap": len(stems_by_split["valid"] & stems_by_split["test"]),
    }

    coco_images_df = pd.DataFrame(image_rows)
    total_unique_stems = len(stems_by_split["train"] | stems_by_split["valid"] | stems_by_split["test"])
    summary = {
        "dataset_root": str(dataset_root),
        "total_images": int(sum(s["image_count"] for s in split_summaries.values())),
        "total_unique_stems": int(total_unique_stems),
        "total_annotations": int(sum(s["annotation_count"] for s in split_summaries.values())),
        "splits": split_summaries,
        "cross_split_stem_leakage": leakage,
    }
    return summary, pd.DataFrame(ann_rows), coco_images_df


def load_and_reconcile_caches(
    v3_dir: Path,
    v4_dir: Path,
    coco_images_df: pd.DataFrame,
    mask_threshold: float = 0.5,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load cached SAM3 particle and image CSVs from V3 (train) + V4 (valid+test) without re-running SAM3."""
    v3_dir = Path(v3_dir)
    v4_dir = Path(v4_dir)

    exp_tag = f"threshold_{int(round(mask_threshold * 10)):02d}"
    v3_pf_path = v3_dir / "experiments" / exp_tag / "particle_features.csv"
    v3_ie_path = v3_dir / "experiments" / exp_tag / "image_estimates.csv"
    v4_pf_path = v4_dir / "experiments" / exp_tag / "particle_features.csv"
    v4_ie_path = v4_dir / "experiments" / exp_tag / "image_estimates.csv"

    for p in (v3_pf_path, v3_ie_path, v4_pf_path, v4_ie_path):
        if not p.is_file():
            raise FileNotFoundError(f"Expected cached CSV missing: {p}")

    v3_pf = pd.read_csv(v3_pf_path, low_memory=False)
    v3_ie = pd.read_csv(v3_ie_path, low_memory=False)
    v4_pf = pd.read_csv(v4_pf_path, low_memory=False)
    v4_ie = pd.read_csv(v4_ie_path, low_memory=False)

    # Align schema across V3 (single-split train) and V4 (multi-split valid+test)
    v3_pf = v3_pf.copy()
    v3_pf["cache_source"] = "V3_train"
    v3_pf["source_split"] = "train"
    v3_pf["source_image_id"] = v3_pf["image_id"]
    v3_pf["source_annotation_id"] = v3_pf["annotation_id"]

    v4_pf = v4_pf.copy()
    v4_pf["cache_source"] = "V4_valid_test"

    v3_ie = v3_ie.copy()
    v3_ie["cache_source"] = "V3_train"
    v3_ie["source_split"] = "train"
    v3_ie["source_image_id"] = v3_ie["image_id"]

    v4_ie = v4_ie.copy()
    v4_ie["cache_source"] = "V4_valid_test"

    # Global unique key combining split + source_image_id
    for df in (v3_pf, v4_pf, v3_ie, v4_ie):
        df["base_stem"] = df["file_name"].map(roboflow_base_stem)
        df["global_image_key"] = df["source_split"].astype(str) + "::" + df["source_image_id"].astype(str)

    # Deduplication markers inside train (exact 2 Roboflow augmentations per stem)
    # Sort deterministically by source_split, base_stem, source_image_id
    all_ie = pd.concat([v3_ie, v4_ie], ignore_index=True)
    all_ie = all_ie.sort_values(["source_split", "source_image_id"]).reset_index(drop=True)

    stem_rank = all_ie.groupby(["source_split", "base_stem"]).cumcount() + 1
    all_ie["stem_replicate_rank"] = stem_rank
    all_ie["is_unique_stem_rep1"] = stem_rank == 1
    all_ie["is_unique_stem_rep2"] = stem_rank == 2

    rep_map = all_ie.set_index("global_image_key")[["stem_replicate_rank", "is_unique_stem_rep1", "is_unique_stem_rep2"]]

    all_pf = pd.concat([v3_pf, v4_pf], ignore_index=True)
    all_pf = all_pf.join(rep_map, on="global_image_key")

    # Compute derived exact and bounded morphometric descriptors (Part 4 A1)
    all_pf = enrich_particle_geometry(all_pf)

    # Build full image-level reconciliation audit covering all 5,633 COCO images
    cached_keys = set(all_ie["global_image_key"])
    coco_df = coco_images_df.copy()
    coco_df["global_image_key"] = coco_df["split"].astype(str) + "::" + coco_df["source_image_id"].astype(str)

    ie_lookup = all_ie.set_index("global_image_key")
    audit_rows: list[dict[str, Any]] = []
    for _, row in coco_df.iterrows():
        key = row["global_image_key"]
        in_cache = key in cached_keys
        if in_cache:
            ie_row = ie_lookup.loc[key]
            cache_src = str(ie_row["cache_source"])
            rep_rank = int(ie_row["stem_replicate_rank"])
            succ = int(ie_row["successful_segmentations"])
            empty_m = int(ie_row["empty_masks_after_refinement"])
            fail_m = int(ie_row["failed_segmentations"])
            has_primary_valid = pd.notna(ie_row["sam3_mask_area_flc_percent"])
            excl_reason = "" if has_primary_valid else "no_fine_or_coarse_annotations_in_image"
        else:
            cache_src = "not_in_sam3_cache"
            rep_rank = 1
            succ = 0
            empty_m = 0
            fail_m = 0
            has_primary_valid = False
            excl_reason = "excluded_by_v4_primary_only_filter_unsure_only"

        audit_rows.append(
            {
                "split": row["split"],
                "source_image_id": int(row["source_image_id"]),
                "file_name": row["file_name"],
                "base_stem": row["base_stem"],
                "in_sam3_cache": in_cache,
                "cache_source": cache_src,
                "stem_replicate_rank": rep_rank,
                "is_canonical_unique_stem": in_cache and (rep_rank == 1),
                "total_coco_annotations": int(row["total_annotations"]),
                "fine_annotations": int(row["fine_count"]),
                "coarse_annotations": int(row["coarse_count"]),
                "touching_annotations": int(row["touching_count"]),
                "unsure_annotations": int(row["unsure_count"]),
                "successful_segmentations": succ,
                "empty_masks_after_refinement": empty_m,
                "failed_segmentations": fail_m,
                "valid_for_primary_flc": bool(has_primary_valid),
                "exclusion_or_note": excl_reason,
            }
        )

    audit_df = pd.DataFrame(audit_rows)

    meta = {
        "mask_threshold": float(mask_threshold),
        "coco_total_images": int(len(coco_df)),
        "cached_total_images": int(len(all_ie)),
        "uncached_images": int(len(coco_df) - len(all_ie)),
        "cached_unique_stems": int(all_ie["is_unique_stem_rep1"].sum()),
        "cached_unique_valid_primary": int(all_ie[all_ie["is_unique_stem_rep1"]]["sam3_mask_area_flc_percent"].notna().sum()),
        "total_cached_particles_rows": int(len(all_pf)),
        "total_cached_successful_particles": int((all_pf["segmentation_status"] == "success").sum()),
        "total_empty_masks_after_refinement": int((all_pf["segmentation_status"] != "success").sum()),
        "unique_stem_successful_particles": int(
            ((all_pf["segmentation_status"] == "success") & (all_pf["is_unique_stem_rep1"])).sum()
        ),
    }
    return all_pf, all_ie, audit_df, meta


def enrich_particle_geometry(df: pd.DataFrame) -> pd.DataFrame:
    """Derive complete morphometric geometry columns from cached SAM3 scalar measurements.

    Explicitly documents which descriptors are exact from cached SAM3 masks vs
    axis-aligned bbox bounds vs unavailable without raw per-instance binary masks.
    """
    out = df.copy()
    is_ok = out["segmentation_status"] == "success"

    area = out["mask_area_pixels"].astype(np.float64)
    perim = out["perimeter_pixels"].astype(np.float64)
    solidity = out["solidity"].astype(np.float64)
    circ = out["circularity"].astype(np.float64)
    w = out["mask_bbox_width_pixels"].astype(np.float64)
    h = out["mask_bbox_height_pixels"].astype(np.float64)

    # Exact derived hull area = mask_area / solidity where solidity > 0
    out["convex_hull_area_pixels"] = np.where(is_ok & (solidity > 0), area / solidity, np.nan)
    # Schwartzberg compactness = sqrt(4*pi*A) / P = sqrt(circularity) in [0, 1]
    out["compactness_schwartzberg"] = np.where(is_ok & (circ >= 0), np.sqrt(np.clip(circ, 0.0, None)), np.nan)
    # Polsby-Popper / isoperimetric quotient (= circularity = 4*pi*A / P^2)
    out["compactness_polsby_popper"] = np.where(is_ok & (perim > 0), (4.0 * math.pi * area) / (perim * perim), np.nan)
    # Isoperimetric ratio = P^2 / (4*pi*A)
    out["isoperimetric_ratio"] = np.where(is_ok & (area > 0), (perim * perim) / (4.0 * math.pi * area), np.nan)
    # Inverse aspect ratio (1 / aspect_ratio in (0, 1]) for bounded shape penalization
    ar = out["aspect_ratio"].astype(np.float64)
    out["inv_aspect_ratio"] = np.where(is_ok & (ar > 0), 1.0 / ar, np.nan)

    # Axis-aligned mask bounding box span bounds (NOT rotated ellipse axes or true Feret)
    out["bbox_major_span_pixels"] = np.where(is_ok, np.maximum(w, h), np.nan)
    out["bbox_minor_span_pixels"] = np.where(is_ok, np.minimum(w, h), np.nan)
    out["bbox_diagonal_upper_bound_pixels"] = np.where(is_ok, np.hypot(w, h), np.nan)

    # Mark exact pixel-moment features requiring raw 2D mask persistence as NaN on scalar-cache table
    # (quantified empirically on the 20 cached threshold-0.5 mask PNGs via validate_representative_png_geometry)
    out["major_axis_length_pixels"] = np.nan
    out["minor_axis_length_pixels"] = np.nan
    out["eccentricity"] = np.nan
    out["feret_diameter_pixels"] = np.nan
    out["geometry_provenance"] = np.where(
        is_ok,
        "exact_scalar_sam3_plus_derived_hull_compactness;ellipse_feret_requires_raw_2d_masks",
        "empty_or_failed_mask",
    )
    return out


def validate_representative_png_geometry(v3_dir: Path, v4_dir: Path, mask_threshold: float = 0.5) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Extract exact rotated ellipse axes, eccentricity, and Feret diameter on cached threshold_05 mask PNGs.

    The V3 and V4 runs saved full binary class-union mask PNGs for 10 representative images each
    (20 images total) under `visualisations/masks/`. Measuring connected components on those
    actual 2D masks provides empirical verification of ellipse axes, eccentricity, and Feret
    diameter alongside bbox-span correlations.
    """
    exp_tag = f"threshold_{int(round(mask_threshold * 10)):02d}"
    rows: list[dict[str, Any]] = []

    for split_label, run_dir in (("V3_train", Path(v3_dir)), ("V4_valid_test", Path(v4_dir))):
        mask_dir = run_dir / "visualisations" / "masks"
        if not mask_dir.is_dir():
            continue
        for cls in ("fine", "coarse"):
            for png_path in sorted(mask_dir.glob(f"*_{exp_tag}_{cls}.png")):
                arr = np.array(Image.open(png_path).convert("L"))
                # Body below the 38px header banner is 640x640
                body = arr[38:, :] if arr.shape[0] > 640 else arr
                binary = (body > 127).astype(np.uint8)
                n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
                for lbl in range(1, n_labels):
                    area = int(stats[lbl, cv2.CC_STAT_AREA])
                    if area < 50:
                        continue
                    comp_mask = (labels == lbl).astype(np.uint8)
                    x, y, bw, bh, _ = stats[lbl]
                    contours, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    if not contours:
                        continue
                    pts = np.vstack(contours)
                    hull = cv2.convexHull(pts).reshape(-1, 2).astype(np.float64)
                    # Exact max Feret diameter = maximum pairwise Euclidean distance among convex hull vertices
                    if len(hull) >= 2:
                        diffs = hull[:, None, :] - hull[None, :, :]
                        feret = float(np.sqrt(np.max(np.sum(diffs * diffs, axis=-1))))
                    else:
                        feret = float(max(bw, bh))

                    # Second-order central moments -> exact ellipse major/minor axes & eccentricity (matching skimage regionprops)
                    ys, xs = np.nonzero(comp_mask)
                    yc = ys.mean()
                    xc = xs.mean()
                    mu20 = np.mean((xs - xc) ** 2)
                    mu02 = np.mean((ys - yc) ** 2)
                    mu11 = np.mean((xs - xc) * (ys - yc))
                    common = math.sqrt(4.0 * mu11 * mu11 + (mu20 - mu02) ** 2)
                    lam1 = max(0.0, 0.5 * (mu20 + mu02 + common))
                    lam2 = max(0.0, 0.5 * (mu20 + mu02 - common))
                    major = 4.0 * math.sqrt(lam1)
                    minor = 4.0 * math.sqrt(lam2)
                    ecc = math.sqrt(max(0.0, 1.0 - (minor / major) ** 2)) if major > 0 else 0.0
                    equiv_d = math.sqrt(4.0 * area / math.pi)
                    bbox_major = float(max(bw, bh))
                    bbox_minor = float(min(bw, bh))
                    bbox_diag = float(math.hypot(bw, bh))

                    rows.append(
                        {
                            "source": split_label,
                            "file_name": png_path.name,
                            "class_label": cls,
                            "area_pixels": area,
                            "equivalent_diameter_pixels": equiv_d,
                            "major_axis_length_pixels": major,
                            "minor_axis_length_pixels": minor,
                            "eccentricity": ecc,
                            "feret_diameter_pixels": feret,
                            "ellipse_aspect_ratio": major / minor if minor > 0 else np.nan,
                            "bbox_major_span_pixels": bbox_major,
                            "bbox_minor_span_pixels": bbox_minor,
                            "bbox_aspect_ratio": bbox_major / bbox_minor if bbox_minor > 0 else np.nan,
                            "bbox_diagonal_pixels": bbox_diag,
                        }
                    )

    rep_df = pd.DataFrame(rows)
    summary: dict[str, Any] = {"component_count": int(len(rep_df))}
    if len(rep_df) > 2:
        for cls in ("fine", "coarse"):
            sub = rep_df[rep_df["class_label"] == cls]
            summary[cls] = {
                "n_components": int(len(sub)),
                "median_major_axis_px": float(sub["major_axis_length_pixels"].median()),
                "median_minor_axis_px": float(sub["minor_axis_length_pixels"].median()),
                "median_eccentricity": float(sub["eccentricity"].median()),
                "median_feret_diameter_px": float(sub["feret_diameter_pixels"].median()),
                "median_ellipse_aspect_ratio": float(sub["ellipse_aspect_ratio"].median()),
            }
        summary["correlations_with_bbox_bounds"] = {
            "feret_vs_bbox_diagonal_pearson_r": float(rep_df["feret_diameter_pixels"].corr(rep_df["bbox_diagonal_pixels"])),
            "feret_vs_bbox_major_pearson_r": float(rep_df["feret_diameter_pixels"].corr(rep_df["bbox_major_span_pixels"])),
            "major_axis_vs_bbox_major_pearson_r": float(rep_df["major_axis_length_pixels"].corr(rep_df["bbox_major_span_pixels"])),
            "minor_axis_vs_bbox_minor_pearson_r": float(rep_df["minor_axis_length_pixels"].corr(rep_df["bbox_minor_span_pixels"])),
            "ellipse_ar_vs_bbox_ar_pearson_r": float(rep_df["ellipse_aspect_ratio"].corr(rep_df["bbox_aspect_ratio"])),
        }
    return rep_df, summary


def load_all_threshold_caches(v3_dir: Path, v4_dir: Path, thresholds: list[float]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load particle_features and image_estimates across all cached mask thresholds (0.3-0.7)."""
    pf_list = []
    ie_list = []
    for t in thresholds:
        exp_tag = f"threshold_{int(round(t * 10)):02d}"
        v3_pf = pd.read_csv(Path(v3_dir) / "experiments" / exp_tag / "particle_features.csv", low_memory=False)
        v3_pf["source_split"] = "train"
        v3_pf["source_image_id"] = v3_pf["image_id"]
        v4_pf = pd.read_csv(Path(v4_dir) / "experiments" / exp_tag / "particle_features.csv", low_memory=False)
        for df in (v3_pf, v4_pf):
            df["base_stem"] = df["file_name"].map(roboflow_base_stem)
            df["global_image_key"] = df["source_split"].astype(str) + "::" + df["source_image_id"].astype(str)
        pf_list.extend([v3_pf, v4_pf])

        v3_ie = pd.read_csv(Path(v3_dir) / "experiments" / exp_tag / "image_estimates.csv", low_memory=False)
        v3_ie["source_split"] = "train"
        v3_ie["source_image_id"] = v3_ie["image_id"]
        v4_ie = pd.read_csv(Path(v4_dir) / "experiments" / exp_tag / "image_estimates.csv", low_memory=False)
        for df in (v3_ie, v4_ie):
            df["base_stem"] = df["file_name"].map(roboflow_base_stem)
            df["global_image_key"] = df["source_split"].astype(str) + "::" + df["source_image_id"].astype(str)
        ie_list.extend([v3_ie, v4_ie])

    all_pf_t = pd.concat(pf_list, ignore_index=True)
    all_ie_t = pd.concat(ie_list, ignore_index=True)
    # Mark canonical unique stem per (mask_threshold, source_split, base_stem)
    all_ie_t = all_ie_t.sort_values(["mask_threshold", "source_split", "source_image_id"]).reset_index(drop=True)
    all_ie_t["is_unique_stem_rep1"] = (
        all_ie_t.groupby(["mask_threshold", "source_split", "base_stem"]).cumcount() == 0
    )
    rep1_keys = set(all_ie_t.loc[all_ie_t["is_unique_stem_rep1"], "global_image_key"])
    all_pf_t["is_unique_stem_rep1"] = all_pf_t["global_image_key"].isin(rep1_keys)
    all_pf_t = enrich_particle_geometry(all_pf_t)
    return all_pf_t, all_ie_t


def compute_overlap_and_touching_audit(pf_df: pd.DataFrame, ie_df: pd.DataFrame) -> dict[str, Any]:
    """Compare instance-level mask sum vs union-area mask measurements and inspect touching particles."""
    ok = pf_df[pf_df["segmentation_status"] == "success"]
    out: dict[str, Any] = {}
    for cohort_name, pf_sub, ie_sub in (
        ("unique_all", ok[ok["is_unique_stem_rep1"]], ie_df[ie_df["is_unique_stem_rep1"]]),
        ("combined_all_cached", ok, ie_df),
    ):
        class_overlap = {}
        for cls in ALL_CLASSES:
            inst_sum = float(pf_sub.loc[pf_sub["class_label"] == cls, "mask_area_pixels"].sum())
            union_col = f"{cls}_mask_union_area_pixels"
            union_sum = float(ie_sub[union_col].sum())
            overlap_px = inst_sum - union_sum
            class_overlap[cls] = {
                "instance_count": int((pf_sub["class_label"] == cls).sum()),
                "instance_area_sum_pixels": inst_sum,
                "class_union_area_sum_pixels": union_sum,
                "intra_class_overlap_pixels": overlap_px,
                "intra_class_overlap_percent_of_instance": float(100.0 * overlap_px / inst_sum) if inst_sum > 0 else 0.0,
            }
        touch = pf_sub[pf_sub["class_label"] == "touching"]
        comp_counts = touch["component_count"].dropna().astype(int)
        cross_overlap = float(ie_sub["fine_coarse_overlap_pixels_excluded"].sum())
        total_fg_union = float(ie_sub["segmented_foreground_union_area_pixels"].sum())
        sum_class_unions = sum(class_overlap[c]["class_union_area_sum_pixels"] for c in ALL_CLASSES)
        cross_all = sum_class_unions - total_fg_union

        out[cohort_name] = {
            "class_overlap": class_overlap,
            "fine_coarse_cross_overlap_pixels": cross_overlap,
            "all_class_cross_overlap_pixels": cross_all,
            "segmented_foreground_union_pixels": total_fg_union,
            "touching_diagnostics": {
                "touching_annotation_count": int(len(touch)),
                "touching_single_component_count": int((comp_counts == 1).sum()),
                "touching_multi_component_count": int((comp_counts >= 2).sum()),
                "touching_multi_component_percent": float(100.0 * (comp_counts >= 2).mean()) if len(comp_counts) else 0.0,
                "touching_mean_components": float(comp_counts.mean()) if len(comp_counts) else 0.0,
                "touching_max_components": int(comp_counts.max()) if len(comp_counts) else 0,
                "touching_median_area_px": float(touch["mask_area_pixels"].median()) if len(touch) else 0.0,
            },
        }
    return out
