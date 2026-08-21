#!/usr/bin/env python3
"""Extract slide resolution metadata (mpp, magnification, level info) to JSON.

This script only describes whole-slide images. It does not inspect patch images
and does not generate patch-level manifest files.

Usage:
    python extract_slide_metadata.py --slides_dir <dir> --output slide_metadata.json --ext .svs
"""

import argparse
import json
import os

from openslide import OpenSlide


def extract(slides_dir, ext):
    results = []
    for root, _, files in os.walk(slides_dir):
        for name in files:
            if not name.lower().endswith(ext.lower()):
                continue
            path = os.path.join(root, name)
            try:
                slide = OpenSlide(path)
                mpp_x = slide.properties.get("openslide.mpp-x")
                mpp_y = slide.properties.get("openslide.mpp-y")
                mag = slide.properties.get("aperio.AppMag") or slide.properties.get("openslide.objective-power")
                results.append({
                    "file_path": path,
                    "slide_id": os.path.splitext(name)[0],
                    "level_count": slide.level_count,
                    "level_dimensions": slide.level_dimensions,
                    "level_downsamples": slide.level_downsamples,
                    "pixel_size": {
                        "x": float(mpp_x) if mpp_x else None,
                        "y": float(mpp_y) if mpp_y else None,
                    },
                    "magnification": mag,
                    "estimated_magnification": round(10.0 / float(mpp_x), 2) if mpp_x else None,
                })
                slide.close()
            except Exception as e:
                print(f"Error processing {path}: {e}")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slides_dir", required=True)
    parser.add_argument("--output", default="slide_metadata.json")
    parser.add_argument("--ext", default=".svs", help="Slide extension, e.g. .svs, .ndpi, .tiff")
    args = parser.parse_args()

    results = extract(args.slides_dir, args.ext)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
    print(f"Saved metadata for {len(results)} slides -> {args.output}")


if __name__ == "__main__":
    main()
