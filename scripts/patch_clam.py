#!/usr/bin/env python3
"""Apply the bundled CLAM improvements to a local CLAM repository.

The skill ships the CLAM modifications under assets/clam_patches/:

  - clam_patches.py      : idempotent (original -> patched) text patches
  - training_metrics.py  : metrics/plots enhancement module (copied into repo)

What gets applied:
  1. Windows robustness fixes (DataLoader num_workers=0, score2percentile).
     The DataLoader worker fixes are applied only on Windows (os.name == 'nt');
     on other platforms they are skipped so parallel loading is preserved.
  2. Extended training metrics + LR/metrics curve generation
     (main.py, utils/core_utils.py, utils/training_metrics.py).

Idempotent and safe: already-patched files are skipped, files are only
changed when the expected original snippet is found, and unrecognized files
are left untouched with a warning.

Usage:
    python patch_clam.py [--clam-root <CLAM repo root>] [--dry-run]

Example:
    python patch_clam.py --clam-root .\\CLAM
"""

import argparse
import importlib.util
import os
import shutil
import sys


def _load_patches():
    here = os.path.dirname(os.path.abspath(__file__))
    assets_dir = os.path.abspath(os.path.join(here, "..", "assets", "clam_patches"))
    mod_path = os.path.join(assets_dir, "clam_patches.py")
    spec = importlib.util.spec_from_file_location("clam_patches", mod_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return assets_dir, mod


def _read_text(path):
    with open(path, "r", encoding="utf-8", newline="") as f:
        return f.read().replace("\r\n", "\n")


def _write_text(path, content):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(content)


def patch_clam(clam_root, dry_run):
    assets_dir, patches = _load_patches()
    changed = skipped = warned = 0

    for entry in patches.TEXT_PATCHES:
        rel, old, new = entry[0], entry[1], entry[2]
        platforms = entry[3] if len(entry) > 3 else None
        path = os.path.join(clam_root, rel)
        if not os.path.isfile(path):
            print(f"[ERROR] File not found: {path}")
            return 1
        if platforms is not None and os.name not in platforms:
            print(
                f"[SKIP] {rel}: Windows-only patch (num_workers), "
                f"skipped on {os.name}"
            )
            skipped += 1
            continue
        content = _read_text(path)
        if new in content:
            print(f"[SKIP] {rel}: already applied")
            skipped += 1
        elif old in content:
            if not dry_run:
                _write_text(path, content.replace(old, new, 1))
            print(f"[OK] {rel}: patched")
            changed += 1
        else:
            print(f"[WARN] {rel}: expected original snippet not found "
                  f"(file may differ from CLAM-master; left untouched)")
            warned += 1

    for src_rel, dst_rel in patches.COPY_FILES:
        src = os.path.join(assets_dir, src_rel)
        dst = os.path.join(clam_root, dst_rel)
        if not os.path.isfile(src):
            print(f"[ERROR] Bundled asset missing: {src}")
            return 1
        if os.path.isfile(dst):
            if _read_text(dst) == _read_text(src):
                print(f"[SKIP] {dst_rel}: already in place")
                skipped += 1
            else:
                if not dry_run:
                    shutil.copy2(src, dst)
                print(f"[OK] {dst_rel}: updated to bundled version")
                changed += 1
        else:
            if not dry_run:
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy2(src, dst)
            print(f"[OK] {dst_rel}: copied")
            changed += 1

    print(f"\nSummary: {changed} applied, {skipped} already applied, {warned} warnings")
    if dry_run:
        print("Dry run: no files were modified.")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--clam-root",
        default="CLAM",
        help="Path to the local CLAM repository root (default: ./CLAM)",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Preview changes without writing"
    )
    args = parser.parse_args()
    sys.exit(patch_clam(args.clam_root, args.dry_run))


if __name__ == "__main__":
    main()
