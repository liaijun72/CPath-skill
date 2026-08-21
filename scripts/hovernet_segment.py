#!/usr/bin/env python3
"""Segment nuclei in sampled patch images with TIAToolbox 2.x HoverNet.

TIAToolbox >= 2.1 deprecated ``NucleusInstanceSegmentor`` and its ``.predict()``
``.dat`` output. This script uses the replacement ``MultiTaskSegmentor`` engine.
Each patch image is processed in WSI/tile mode (``patch_mode=False``) so patches
of any size are tiled at the model's native 0.25 mpp and instances are merged
across tiles. The final per-image results are written as joblib ``.dat`` files in
the same record format consumed by ``aggregate_hovernet.py``.

Patch PNG/JPEG/TIFF files usually carry no mpp metadata. Prefer passing
``--slide_metadata`` from ``extract_slide_metadata.py`` together with
``--sampling_source clam|trident``. For TRIDENT sampled patches, also pass
``--trident_h5_dir`` so the target-magnification mpp can be computed per slide.
``--mpp`` remains a fallback for a single common mpp; ``--mpp_csv`` is an
optional manual override.

Dependencies:
    tiatoolbox (>=2.1), joblib, numpy, matplotlib, shapely

Environment:
    TIAToolbox differs from CLAM/TRIDENT; use a dedicated Python environment.

Usage:
    python hovernet_segment.py --input_dir sampled_patches --output_dir hovernet_results --weights <local_weights> --slide_metadata slide_metadata.json --sampling_source trident --trident_h5_dir <features_dir> --device cuda
"""

import argparse
import csv
import json
import os
from pathlib import Path

import h5py
import joblib
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from tiatoolbox.annotation import SQLiteStore
from tiatoolbox.models import MultiTaskSegmentor
from tiatoolbox.utils.misc import imread
from tiatoolbox.utils.visualization import overlay_prediction_contours


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}

COLOR_DICT = {
    0: ("background", (255, 165, 0)),
    1: ("neoplastic epithelial", (255, 0, 0)),
    2: ("Inflammatory", (255, 255, 0)),
    3: ("Connective", (0, 255, 0)),
    4: ("Dead", (0, 0, 0)),
    5: ("non-neoplastic epithelial", (0, 0, 255)),
}


def geometry_to_contour(geom):
    """Return the exterior coordinates of the largest polygon in a shapely geometry."""
    from shapely.geometry import MultiPolygon, Polygon

    if isinstance(geom, Polygon):
        return [list(pt) for pt in geom.exterior.coords]
    if isinstance(geom, MultiPolygon):
        largest = max(geom.geoms, key=lambda p: p.area)
        return [list(pt) for pt in largest.exterior.coords]
    return []


def load_mpp_map(csv_path):
    """Return ({image_path: (x,y)}, {slide_id: (x,y)}) from a sidecar CSV."""
    image_map = {}
    slide_map = {}
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            image = row.get("image")
            slide_id = row.get("slide_id")
            mpp_x = row.get("mpp_x")
            mpp_y = row.get("mpp_y")
            if mpp_x in (None, "") or mpp_y in (None, ""):
                continue
            value = (float(mpp_x), float(mpp_y))
            if image:
                image_map[Path(image).as_posix()] = value
            if slide_id:
                slide_map[str(slide_id)] = value
    return image_map, slide_map


def load_slide_metadata(metadata_path):
    """Return {slide_id: slide_record} from extract_slide_metadata.py JSON."""
    with open(metadata_path, "r", encoding="utf-8") as f:
        records = json.load(f)
    return {str(r.get("slide_id")): r for r in records if r.get("slide_id")}


def match_slide_id(image_path, slide_ids):
    """Match a sampled-patch path/name to a slide id by longest substring."""
    haystack = image_path.as_posix().lower()
    matches = [sid for sid in slide_ids if sid.lower() in haystack]
    if not matches:
        return None
    return max(matches, key=len)


def trident_slide_mpp(slide_record, trident_h5_dir):
    """Return (mpp_x, mpp_y) at the TRIDENT target magnification for one slide."""
    slide_id = str(slide_record.get("slide_id"))
    h5_path = os.path.join(trident_h5_dir, slide_id + ".h5")
    if not os.path.isfile(h5_path):
        print(f"[WARN] TRIDENT h5 not found for {slide_id}: {h5_path}")
        return None, None
    try:
        with h5py.File(h5_path, "r") as f:
            attrs = dict(f["coords"].attrs)
        patch_size = int(attrs.get("patch_size", 256))
        patch_size_level0 = int(attrs.get("patch_size_level0") or 0)
        if patch_size <= 0 or patch_size_level0 <= 0:
            raise ValueError("invalid patch_size attrs")
        scale = patch_size_level0 / patch_size
    except Exception as e:
        print(f"[WARN] cannot compute TRIDENT mpp for {slide_id}: {e}")
        return None, None
    pixel_size = slide_record.get("pixel_size") or {}
    mpp_x = pixel_size.get("x")
    mpp_y = pixel_size.get("y")
    return (
        None if mpp_x is None else mpp_x * scale,
        None if mpp_y is None else mpp_y * scale,
    )


def read_annotations(db_path, type_name_to_id):
    """Read a TIAToolbox AnnotationStore ``.db`` back into per-nucleus records."""
    store = SQLiteStore.open(db_path)
    try:
        records = []
        for _key, ann in store.items():
            props = dict(ann.properties)

            typ = props.get("type")
            if isinstance(typ, str):
                typ = type_name_to_id.get(typ, typ)

            centroid = props.get("centroid")
            if centroid is None:
                centroid = list(ann.geometry.centroid.coords)[0]

            box = props.get("box")
            if box is None:
                minx, miny, maxx, maxy = ann.geometry.bounds
                box = [minx, miny, maxx, maxy]

            contour = geometry_to_contour(ann.geometry)
            if len(contour) < 3:
                continue

            records.append(
                {
                    "type": typ,
                    "centroid": [float(v) for v in centroid],
                    "box": [float(v) for v in box],
                    "prob": float(props.get("prob", 0.0)),
                    "contour": contour,
                }
            )
        return records
    finally:
        store.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", required=True, help="Folder containing sampled patch images")
    parser.add_argument("--output_dir", default="hovernet_results", help="Output directory")
    parser.add_argument("--model", default="hovernet_fast-pannuke")
    parser.add_argument("--weights", default=None, help="Path to local model weights (.pth/.tar)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--mpp", type=float, default=0.25,
                        help="Source slide level-0 mpp (see extract_slide_metadata.py)")
    parser.add_argument("--mpp_csv", default=None,
                        help="Optional CSV with columns image,mpp_x,mpp_y or slide_id,mpp_x,mpp_y; overrides --mpp")
    parser.add_argument("--slide_metadata", default=None,
                        help="JSON from extract_slide_metadata.py; enables per-slide mpp resolution")
    parser.add_argument("--sampling_source", choices=["clam", "trident"], default="clam",
                        help="How sampled patches were generated: clam uses level-0 mpp, trident uses target-magnification mpp")
    parser.add_argument("--trident_h5_dir", default=None,
                        help="TRIDENT features_<enc> h5 directory, required when --sampling_source trident")
    parser.add_argument("--no_overlay", action="store_true", help="Skip overlay images")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    db_dir = os.path.join(args.output_dir, "_db")
    os.makedirs(db_dir, exist_ok=True)

    segmentor = MultiTaskSegmentor(
        model=args.model,
        weights=args.weights,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=args.device,
    )

    # Recover class-name -> id mapping from the loaded HoVerNet if available.
    model = segmentor.model
    nuc_type_dict = getattr(model, "nuc_type_dict", None)
    type_name_to_id = {}
    type_names = nuc_type_dict or {}
    if nuc_type_dict:
        type_name_to_id = {str(name): int(k) for k, name in nuc_type_dict.items()}

    input_root = Path(args.input_dir)
    image_paths = sorted(p for p in input_root.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    if not image_paths:
        raise SystemExit(f"No images found under {args.input_dir}")
    print(f"Found {len(image_paths)} images")

    image_map, slide_map = load_mpp_map(args.mpp_csv) if args.mpp_csv else ({}, {})
    slide_records = load_slide_metadata(args.slide_metadata) if args.slide_metadata else {}
    slide_ids = list(slide_records)
    manifest_rows = []

    for img_path in image_paths:
        rel_path = img_path.relative_to(input_root)
        rel = rel_path.as_posix()
        save_subdir = os.path.join(args.output_dir, rel_path.parent.as_posix(), img_path.stem)
        os.makedirs(save_subdir, exist_ok=True)
        print(f"Processing {img_path}")
        matched_slide_id = match_slide_id(img_path, slide_ids)
        if matched_slide_id is None:
            matched_slide_id = next((sid for sid in slide_map if sid and sid in rel), None)
        mpp_x = mpp_y = None
        if rel in image_map:
            mpp_x, mpp_y = image_map[rel]
        elif matched_slide_id and matched_slide_id in slide_map:
            mpp_x, mpp_y = slide_map[matched_slide_id]
        elif matched_slide_id and matched_slide_id in slide_records:
            slide_record = slide_records[matched_slide_id]
            if args.sampling_source == "trident":
                if not args.trident_h5_dir:
                    print("[WARN] --trident_h5_dir is required with --sampling_source trident")
                else:
                    mpp_x, mpp_y = trident_slide_mpp(slide_record, args.trident_h5_dir)
            else:
                pixel_size = slide_record.get("pixel_size") or {}
                mpp_x = pixel_size.get("x")
                mpp_y = pixel_size.get("y")
        if mpp_x is None or mpp_y is None:
            mpp_x, mpp_y = (args.mpp, args.mpp)
        wsireader_kwargs = {"mpp": (mpp_x, mpp_y)}

        try:
            out = segmentor.run(
                [str(img_path)],
                patch_mode=False,
                save_dir=db_dir,
                output_type="annotationstore",
                wsireader_kwargs=wsireader_kwargs,
                overwrite=True,
            )
            db_paths = next(iter(out.values()))
            if isinstance(db_paths, (list, tuple)):
                db_candidates = [p for p in db_paths if str(p).endswith(".db")]
                db_path = db_candidates[0] if db_candidates else db_paths[0]
            else:
                db_path = db_paths
            records = read_annotations(db_path, type_name_to_id)
        except Exception as e:
            print(f"  ERROR: {e}")
            continue

        if not records:
            print("  No nuclei detected")
            continue

        inst_dict = {i + 1: r for i, r in enumerate(records)}
        dat_path = os.path.join(save_subdir, img_path.stem + ".dat")
        joblib.dump(inst_dict, dat_path)
        dat_rel = os.path.relpath(dat_path, args.output_dir).replace("\\", "/")
        manifest_rows.append(
            {
                "slide_id": matched_slide_id or "",
                "mpp_x": mpp_x,
                "mpp_y": mpp_y,
            }
        )

        if not args.no_overlay:
            try:
                tile_img = imread(str(img_path))
                overlay_inst_dict = {
                    k: {**v, "contour": np.asarray(v["contour"], dtype=np.int32)}
                    for k, v in inst_dict.items()
                }
                overlay = overlay_prediction_contours(
                    canvas=tile_img,
                    inst_dict=overlay_inst_dict,
                    type_colours=COLOR_DICT,
                    line_thickness=2,
                    draw_dot=False,
                )
                fig, ax = plt.subplots(1, 2, figsize=(17, 6))
                ax[0].imshow(tile_img); ax[0].axis("off"); ax[0].set_title("Original")
                ax[1].imshow(overlay); ax[1].axis("off"); ax[1].set_title("Predictions")

                present_types = sorted({int(v["type"]) for v in inst_dict.values()})
                handles = []
                for tid in present_types:
                    color = COLOR_DICT.get(tid, (str(tid), (255, 255, 255)))[1]
                    name = type_names.get(tid) or COLOR_DICT.get(tid, (str(tid),))[0]
                    handles.append(
                        mpatches.Patch(
                            color=tuple(c / 255.0 for c in color),
                            label=f"{tid}: {name}",
                        )
                    )
                if handles:
                    ax[1].legend(
                        handles=handles,
                        loc="upper left",
                        bbox_to_anchor=(1.02, 1.0),
                        fontsize=7,
                        framealpha=0.9,
                        borderaxespad=0.0,
                    )

                fig.tight_layout(rect=[0, 0, 0.84, 1])
                overlay_path = os.path.join(save_subdir, img_path.stem + "_overlay.png")
                fig.savefig(overlay_path, dpi=300, bbox_inches="tight")
                plt.close(fig)
            except Exception as e:
                print(f"  Overlay skipped: {e}")

    if manifest_rows:
        unique_rows = []
        seen = set()
        for row in manifest_rows:
            key = (row["slide_id"], row["mpp_x"], row["mpp_y"])
            if key in seen:
                continue
            seen.add(key)
            unique_rows.append(row)
        manifest_path = os.path.join(args.output_dir, "_pixel_size.csv")
        with open(manifest_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["slide_id", "mpp_x", "mpp_y"])
            writer.writeheader()
            writer.writerows(unique_rows)
        print(f"Saved pixel-size manifest -> {manifest_path}")

    print("Done")


if __name__ == "__main__":
    main()
