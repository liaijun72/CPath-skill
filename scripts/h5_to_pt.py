#!/usr/bin/env python3
"""Convert TRIDENT patch-feature H5 files to CLAM pt_files format.

TRIDENT (run_batch_of_slides.py --task feat) writes one H5 per slide under
<job_dir>/<mag>x_<ps>px_<ov>px_overlap/features_<enc>/<slide>.h5, containing
datasets `features` (n_patches, dim) and `coords` (n_patches, 2).

CLAM's Generic_MIL_Dataset loads `<data_dir>/pt_files/<slide_id>.pt` (a bare
features tensor) by default. This script converts each H5 into that layout so
CLAM training/eval works without editing CLAM's source files.

Usage:
    python h5_to_pt.py --h5_dir <features_<enc> dir> --output_dir <clam data dir> [--include_h5]

Example:
    python h5_to_pt.py --h5_dir .\trident_processed\20x_256px_0px_overlap\features_uni_v1 --output_dir .\clam_data
"""

import argparse
import os
import shutil
import sys

import h5py
import torch


def convert(h5_dir: str, output_dir: str, include_h5: bool) -> int:
    h5_dir = os.path.abspath(h5_dir)
    output_dir = os.path.abspath(output_dir)
    pt_dir = os.path.join(output_dir, "pt_files")
    os.makedirs(pt_dir, exist_ok=True)
    if include_h5:
        h5_out = os.path.join(output_dir, "h5_files")
        os.makedirs(h5_out, exist_ok=True)

    h5_files = sorted(f for f in os.listdir(h5_dir) if f.endswith(".h5"))
    if not h5_files:
        print(f"[ERROR] No .h5 files found in {h5_dir}")
        return 1

    converted = 0
    for name in h5_files:
        slide_id = name[:-3]  # strip ".h5"
        src = os.path.join(h5_dir, name)
        with h5py.File(src, "r") as f:
            if "features" not in f:
                print(f"[SKIP] {name}: no 'features' dataset")
                continue
            features = f["features"][:]
        torch.save(torch.from_numpy(features), os.path.join(pt_dir, f"{slide_id}.pt"))
        if include_h5:
            shutil.copy2(src, os.path.join(h5_out, name))
        converted += 1
        print(f"[OK] {slide_id}: features {features.shape} -> pt_files/{slide_id}.pt")

    print(f"Converted {converted} slides into {pt_dir}")
    if include_h5:
        print(f"Copied H5 files into {h5_out}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h5_dir", required=True,
                        help="TRIDENT features_<enc> directory with per-slide .h5 files")
    parser.add_argument("--output_dir", required=True,
                        help="CLAM dataset dir; pt_files/ will be created inside it")
    parser.add_argument("--include_h5", action="store_true",
                        help="Also copy .h5 files into <output_dir>/h5_files (e.g. for heatmaps)")
    args = parser.parse_args()
    sys.exit(convert(args.h5_dir, args.output_dir, args.include_h5))


if __name__ == "__main__":
    main()
