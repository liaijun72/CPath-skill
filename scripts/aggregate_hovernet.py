#!/usr/bin/env python3
"""Aggregate TIAToolbox HoverNet ``.dat`` predictions into an analysis table.

For each ``.dat`` file, loads the instance dict and extracts per-nucleus fields
(``type``, ``centroid``, ``box``, ``prob``) plus contour-based morphology
(area, major/minor axis length, roughness). The full table is saved as Parquet
(default, analysis-friendly) and the first N rows as a CSV preview.

Dependencies: joblib pandas numpy shapely pyarrow (for Parquet)

Environment: use a dedicated environment (not the CLAM/TRIDENT env).

Usage:
    python aggregate_hovernet.py --input_dir processed_results --output_dir agg --format parquet --preview_rows 5
"""

import argparse
import csv
import os
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from shapely import Polygon


def contour_features(contour, pixel_size_x=1.0, pixel_size_y=1.0):
    polygon = Polygon(contour)
    area = polygon.area * pixel_size_x * pixel_size_y

    min_rect = polygon.minimum_rotated_rectangle
    rect_coords = list(min_rect.exterior.coords)
    edge_lengths = [
        np.sqrt(
            ((rect_coords[i][0] - rect_coords[i - 1][0]) * pixel_size_x) ** 2
            + ((rect_coords[i][1] - rect_coords[i - 1][1]) * pixel_size_y) ** 2
        )
        for i in range(1, len(rect_coords))
    ]
    major_axis = max(edge_lengths) if edge_lengths else 0.0
    minor_axis = min(edge_lengths) if edge_lengths else 0.0

    perimeter = polygon.length * (pixel_size_x + pixel_size_y) / 2
    roughness = perimeter / np.sqrt(area) if area > 0 else 0.0
    return area, major_axis, minor_axis, roughness


def is_valid_predictions(data):
    if not isinstance(data, dict) or not data:
        return False
    key = next(iter(data))
    return isinstance(data[key], dict) and any(k in data[key] for k in ("box", "centroid", "contour", "type"))


def load_predictions(path):
    data = joblib.load(str(path))
    if not is_valid_predictions(data):
        return None
    return data


def load_pixel_size_map(csv_path):
    """Return ({dat_file: (x,y)}, {image_stem: (x,y)}, {slide_id: (x,y)})."""
    dat_map = {}
    image_map = {}
    slide_map = {}
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fields = set(reader.fieldnames or [])
        for row in reader:
            mpp_x = row.get("mpp_x")
            mpp_y = row.get("mpp_y")
            if mpp_x in (None, "") or mpp_y in (None, ""):
                continue
            value = (float(mpp_x), float(mpp_y))
            if "dat_file" in fields and row.get("dat_file"):
                dat_map[Path(row["dat_file"]).as_posix()] = value
            if "image" in fields and row.get("image"):
                image_map[Path(row["image"]).stem] = value
            if "slide_id" in fields and row.get("slide_id"):
                slide_map[str(row["slide_id"])] = value
    return dat_map, image_map, slide_map


def clean_group_name(name):
    """Normalize common trident_heatmap group names like ``label_X_pred_0`` to ``X``."""
    name = str(name).strip()
    if name.startswith("label_"):
        name = name[len("label_"):]
    name = re.sub(r"_pred_.*$", "", name)
    return name


def aggregate(input_dir, output_dir, pixel_size_x, pixel_size_y, fmt, preview_rows, pixel_size_csv=None):
    dat_map, image_map, slide_map = load_pixel_size_map(pixel_size_csv) if pixel_size_csv else ({}, {}, {})
    files = sorted(Path(input_dir).rglob("*.dat"))
    rows = []
    for f in files:
        preds = load_predictions(f)
        if preds is None:
            continue
        rel = f.relative_to(input_dir).as_posix()
        matched_slide_id = next((sid for sid in slide_map if sid and sid in rel), None)
        scale = dat_map.get(rel) or image_map.get(f.stem)
        if scale is None:
            if matched_slide_id:
                scale = slide_map[matched_slide_id]
        if scale is None:
            scale = (pixel_size_x, pixel_size_y)
            if pixel_size_csv:
                print(f"  [WARN] no pixel size for {rel}; using scalar fallback")
        parts = Path(rel).parts
        group = clean_group_name(parts[0] if parts else f.stem)
        for nid, value in preds.items():
            contour = value.get("contour")
            if contour is None or len(contour) < 3:
                continue
            area, major, minor, rough = contour_features(contour, scale[0], scale[1])
            box = value.get("box", [np.nan] * 4)
            centroid = value.get("centroid", [np.nan, np.nan])
            rows.append({
                "source_file": rel,
                "img": f.stem,
                "group": group,
                "slide_id": matched_slide_id or "",
                "nucleus_id": nid,
                "type": value.get("type"),
                "prob": value.get("prob"),
                "centroid_x": centroid[0],
                "centroid_y": centroid[1],
                "box_x_min": box[0],
                "box_y_min": box[1],
                "box_x_max": box[2],
                "box_y_max": box[3],
                "area": area,
                "major_axis_length": major,
                "minor_axis_length": minor,
                "roughness": rough,
            })

    if not rows:
        raise SystemExit("No valid .dat files found")

    df = pd.DataFrame(rows)
    os.makedirs(output_dir, exist_ok=True)

    if fmt == "parquet":
        full_path = os.path.join(output_dir, "all_predictions.parquet")
        df.to_parquet(full_path, index=False)
    elif fmt == "feather":
        full_path = os.path.join(output_dir, "all_predictions.feather")
        df.to_feather(full_path)
    else:
        full_path = os.path.join(output_dir, "all_predictions.csv")
        df.to_csv(full_path, index=False)

    preview_path = os.path.join(output_dir, "preview.csv")
    df.head(preview_rows).to_csv(preview_path, index=False)

    print(f"Saved full table ({df.shape}) -> {full_path}")
    print(f"Saved preview ({preview_rows} rows) -> {preview_path}")
    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--output_dir", default="aggregated")
    parser.add_argument("--pixel_size_x", type=float, default=1.0)
    parser.add_argument("--pixel_size_y", type=float, default=1.0)
    parser.add_argument("--pixel_size_csv", default=None,
                        help="Optional manifest with dat_file/image,mpp_x,mpp_y")
    parser.add_argument("--format", choices=["parquet", "feather", "csv"], default="parquet")
    parser.add_argument("--preview_rows", type=int, default=5)
    args = parser.parse_args()
    aggregate(args.input_dir, args.output_dir, args.pixel_size_x, args.pixel_size_y,
              args.format, args.preview_rows, args.pixel_size_csv)


if __name__ == "__main__":
    main()
