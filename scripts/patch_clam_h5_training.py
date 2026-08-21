#!/usr/bin/env python3
"""Optional patch: let CLAM training/eval read H5 features directly.

This enables CLAM's built-in ``load_from_h5(True)`` path via a new
``--use_h5`` flag on ``main.py`` and ``eval.py``. With it, CLAM reads
``<data_dir>/h5_files/<slide_id>.h5`` (containing ``features`` and ``coords``)
instead of ``pt_files/<slide_id>.pt``. This avoids the h5-to-pt conversion when
features come from TRIDENT.

Default is unchanged: without ``--use_h5``, CLAM keeps using ``pt_files``.

Usage:
    python patch_clam_h5_training.py --clam-root <CLAM repo root> [--dry-run]

Then run training/evaluation with ``--use_h5``.
"""

import argparse
import os
import sys


PATCHES = [
    (
        "main.py",
        "parser.add_argument('--testing', action='store_true', default=False, help='debugging tool')\n",
        "parser.add_argument('--testing', action='store_true', default=False, help='debugging tool')\n"
        "parser.add_argument('--use_h5', action='store_true', default=False, help='load features from h5_files instead of pt_files')\n",
    ),
    (
        "main.py",
        "        datasets = (train_dataset, val_dataset, test_dataset)\n",
        "        datasets = (train_dataset, val_dataset, test_dataset)\n"
        "        if args.use_h5:\n"
        "            train_dataset.load_from_h5(True)\n"
        "            val_dataset.load_from_h5(True)\n"
        "            test_dataset.load_from_h5(True)\n",
    ),
    (
        "eval.py",
        "parser.add_argument('--embed_dim', type=int, default=1024)\n",
        "parser.add_argument('--embed_dim', type=int, default=1024)\n"
        "parser.add_argument('--use_h5', action='store_true', default=False, help='load features from h5_files instead of pt_files')\n",
    ),
    (
        "eval.py",
        "        model, patient_results, test_error, auc, df  = eval(split_dataset, args, ckpt_paths[ckpt_idx])\n",
        "        if args.use_h5:\n"
        "            split_dataset.load_from_h5(True)\n"
        "        model, patient_results, test_error, auc, df  = eval(split_dataset, args, ckpt_paths[ckpt_idx])\n",
    ),
]


def _read(path):
    with open(path, "r", encoding="utf-8", newline="") as f:
        return f.read().replace("\r\n", "\n")


def _write(path, content):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(content)


def patch(clam_root, dry_run):
    contents = {}
    for rel, _, _ in PATCHES:
        path = os.path.join(clam_root, rel)
        if not os.path.isfile(path):
            print(f"[ERROR] File not found: {path}")
            return 1
        contents[rel] = _read(path)

    if all("--use_h5" in c for c in contents.values()):
        print("[SKIP] main.py / eval.py: optional --use_h5 patch already applied")
        return 0

    for rel, old, new in PATCHES:
        content = contents[rel]
        if new in content:
            print(f"[SKIP] {rel}: already applied")
            continue
        if old in content:
            if not dry_run:
                content = content.replace(old, new, 1)
            print(f"[OK] {rel}: patched")
            contents[rel] = content
        else:
            print(f"[WARN] {rel}: expected anchor not found (left untouched)")
            return 1

    if dry_run:
        print("Dry run: no files were modified.")
        return 0

    for rel, content in contents.items():
        _write(os.path.join(clam_root, rel), content)
    print("Reminder: run training/eval with --use_h5 to read h5_files/<slide_id>.h5; "
          "without the flag, CLAM keeps using pt_files.")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clam-root", default="CLAM",
                        help="Path to the local CLAM repository root (default: ./CLAM)")
    parser.add_argument("--dry-run", action="store_true", help="Preview changes without writing")
    args = parser.parse_args()
    sys.exit(patch(args.clam_root, args.dry_run))


if __name__ == "__main__":
    main()
