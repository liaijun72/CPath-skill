#!/usr/bin/env python3
"""Standalone CLAM attention heatmap from TRIDENT precomputed features.

Unlike CLAM's create_heatmaps.py, this script does NOT segment, patch, or
re-extract features. Tissue segmentation and patch features are taken from
TRIDENT (h5 files containing features + coords + metadata attrs). The CLAM
model is used only to turn patch features into attention scores, and the
heatmap is drawn directly on the pyramid level TRIDENT used for extraction,
so the drawn block size always equals the coordinate stride (no gaps).

Good ideas from CLAM are kept: score2percentile normalization, alpha blending
over the original slide, configurable colormap, top-k sampling, and
multi-source (per-class) data directories.

Usage:
    python trident_heatmap.py --config_file trident_heatmap_config.yaml \
        --clam-root <path-to-CLAM-repo>
"""

import argparse
import gc
import os
import sys

import h5py
import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image, ImageDraw

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


# ---------------------------------------------------------------------------
# CLAM model helpers (minimal, no CLAM preprocessing)
# ---------------------------------------------------------------------------
def load_clam_model(clam_root, model_cfg, device):
    """Load a trained CLAM model from a checkpoint (same as CLAM initiate_model)."""
    sys.path.insert(0, str(clam_root))
    from utils.eval_utils import initiate_model

    args = argparse.Namespace(**model_cfg)
    return initiate_model(args, model_cfg["ckpt_path"], device=device)


def infer_single_slide(model, features, label, reverse_label_dict, device, k=1):
    """Attention inference for one slide bag (CLAM_SB / CLAM_MB)."""
    from models.model_clam import CLAM_MB, CLAM_SB

    features = features.to(device)
    with torch.inference_mode():
        if isinstance(model, (CLAM_SB, CLAM_MB)):
            logits, Y_prob, Y_hat, A, _ = model(features)
            Y_hat = Y_hat.item()
            if isinstance(model, CLAM_MB):
                A = A[Y_hat]
            A = A.view(-1, 1).cpu().numpy()
        else:
            raise NotImplementedError(
                "Only CLAM_SB / CLAM_MB are supported by this script."
            )
        print(
            "Y_hat: {}, Y: {}, Y_prob: {}".format(
                reverse_label_dict[Y_hat],
                label,
                ["{:.4f}".format(p) for p in Y_prob.cpu().flatten()],
            )
        )
        probs, ids = torch.topk(Y_prob, k)
        probs = probs[-1].cpu().numpy()
        ids = ids[-1].cpu().numpy()
        preds_str = np.array([reverse_label_dict[idx] for idx in ids])
    return ids, preds_str, probs, A


def attention_only(model, features, Y_hat, device):
    """Per-patch attention (used for the fine heatmap from overlap features)."""
    from models.model_clam import CLAM_MB, CLAM_SB

    features = features.to(device)
    with torch.inference_mode():
        A = model(features, attention_only=True)
        if isinstance(model, CLAM_MB):
            A = A[Y_hat]
        elif isinstance(A, (list, tuple)):
            A = A[Y_hat]
        A = A.view(-1, 1).cpu().numpy()
    return A


# ---------------------------------------------------------------------------
# Heatmap drawing (coordinate-system aware, CLAM-style rendering)
# ---------------------------------------------------------------------------
def score2percentile(score, ref):
    """CLAM-style percentile normalization (flattens 2D ref arrays)."""
    from scipy.stats import percentileofscore

    ref = np.asarray(ref)
    if ref.ndim > 1:
        ref = ref.flatten()
    return percentileofscore(ref, score)


def to_percentiles(scores, ref_scores):
    return np.array([score2percentile(s, ref_scores) for s in scores])


def load_tissue_mask(contours_dir, slide_id, canvas_size, scale):
    """Rasterize TRIDENT tissue contours (GeoJSON, level-0 coords) to the canvas."""
    if not contours_dir:
        return None
    path = os.path.join(contours_dir, slide_id + ".geojson")
    if not os.path.isfile(path):
        print("[WARN] contours geojson not found: {}".format(path))
        return None
    import json

    with open(path, "r", encoding="utf-8") as f:
        gj = json.load(f)
    mask = Image.new("L", canvas_size, 0)
    draw = ImageDraw.Draw(mask)
    for feat in gj.get("features", []):
        geom = feat.get("geometry", {})
        if geom.get("type") in ("Polygon", "MultiPolygon"):
            polys = geom["coordinates"]
            if geom["type"] == "Polygon":
                polys = [polys]
            for poly in polys:
                pts = [(int(x * scale), int(y * scale)) for x, y in poly[0]]
                if len(pts) >= 3:
                    draw.polygon(pts, fill=255)
    return np.asarray(mask, dtype=bool)


def draw_heatmap(
    scores,
    coords,
    canvas,
    block,
    coord_scale,
    alpha=0.4,
    cmap="jet",
    use_ref_scores=True,
    ref_scores=None,
    tissue_mask=None,
):
    """Accumulate attention blocks onto a pre-built canvas.

    block: drawn block size in canvas pixels (expected to equal the coordinate
           stride on the canvas, so blocks tile without gaps).
    coord_scale: canvas pixels per level-0 pixel
                 (canvas coordinate = round(level0_coord * coord_scale)).
    """
    region_size = canvas.size
    scores = np.asarray(scores).flatten()
    coords = np.asarray(coords)
    if use_ref_scores and ref_scores is not None:
        scores = to_percentiles(scores, ref_scores)
        scores = scores / 100.0

    overlay = np.zeros((region_size[1], region_size[0]), dtype=np.float32)
    counter = np.zeros((region_size[1], region_size[0]), dtype=np.uint16)
    for sc, (x, y) in zip(scores, coords):
        cx = int(round(x * coord_scale))
        cy = int(round(y * coord_scale))
        if cx >= region_size[0] or cy >= region_size[1]:
            continue
        xe = min(cx + block, region_size[0])
        ye = min(cy + block, region_size[1])
        overlay[cy:ye, cx:xe] += sc
        counter[cy:ye, cx:xe] += 1

    hm_mask = counter > 0
    overlay[hm_mask] /= counter[hm_mask]
    if tissue_mask is not None:
        hm_mask &= tissue_mask

    orig = np.asarray(canvas)
    out = orig.copy()
    cmap_obj = plt.get_cmap(cmap)
    band_h = 1024
    for y0 in range(0, region_size[1], band_h):
        y1 = min(y0 + band_h, region_size[1])
        seg = overlay[y0:y1]
        colored = np.asarray(cmap_obj(seg, bytes=True)[:, :, :3], dtype=np.float32)
        m = hm_mask[y0:y1]
        if m.any():
            blended = alpha * colored + (1 - alpha) * orig[y0:y1].astype(np.float32)
            out[y0:y1][m] = blended[m].astype(np.uint8)

    print(
        "  canvas {}x{}, block {} px, {}/{} pixels covered".format(
            region_size[0],
            region_size[1],
            block,
            int(hm_mask.sum()),
            hm_mask.size,
        )
    )
    img = Image.fromarray(out)
    del out, orig, overlay, counter
    gc.collect()
    return img, canvas


# ---------------------------------------------------------------------------
# TRIDENT h5 helpers
# ---------------------------------------------------------------------------
def read_trident_h5(path):
    with h5py.File(path, "r") as f:
        feats = f["features"][:]
        coords = f["coords"][:]
        attrs = {k: f["coords"].attrs[k] for k in f["coords"].attrs}
    return feats, coords, attrs


def level0_stride(coords):
    ux = np.unique(coords[:, 0])
    if len(ux) > 1:
        return int(round(np.median(np.diff(ux))))
    return None


def pick_extraction_level(slide, patch_size_level0, patch_size):
    """Level whose downsample is closest to patch_size_level0 / patch_size."""
    target = patch_size_level0 / max(patch_size, 1)
    levels = slide.level_downsamples
    best = int(np.argmin([abs(float(d) - target) for d in levels]))
    return best


def resolve_unified_patch_size(hm_cfg, process_df, data_cfg):
    """Return the unified canvas block size.

    ``unified_patch_size`` may be an integer or ``auto``. When ``auto``, use the
    TRIDENT ``patch_size`` stored in each feature h5; the batch should use one
    patch_size, but if inconsistent values are found we warn and keep the first.
    """
    raw = hm_cfg.get("unified_patch_size", "auto")
    if isinstance(raw, int) and not isinstance(raw, bool):
        return int(raw)

    patch_sizes = []
    for j in range(len(process_df)):
        sid = process_df.loc[j, "slide_id"]
        try:
            h5_path = os.path.join(data_cfg["precomputed_h5_dir"], sid + ".h5")
            _, _, attrs = read_trident_h5(h5_path)
            patch_sizes.append(int(attrs.get("patch_size") or 256))
        except Exception as e:  # noqa: BLE001
            print("[WARN] cannot read patch_size for {}: {}".format(sid, e))

    if not patch_sizes:
        print("[WARN] no patch_size attrs found; unified_patch_size falls back to 256")
        return 256

    resolved = patch_sizes[0]
    if any(ps != resolved for ps in patch_sizes):
        print(
            "[WARN] inconsistent TRIDENT patch_size values {}; "
            "using first value {} as unified_patch_size".format(
                sorted(set(patch_sizes)), resolved
            )
        )
    print("  unified_patch_size (auto) = {}".format(resolved))
    return resolved


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config_file", required=True, help="Path to the YAML config")
    parser.add_argument("--clam-root", default="CLAM", help="Path to the CLAM repository")
    parser.add_argument("--save_exp_code", default=None, help="Override save_exp_code")
    parser.add_argument("--device", default=None, help="Override device (e.g. cuda:0)")
    args = parser.parse_args()

    with open(args.config_file, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    model_cfg = cfg["model_arguments"]
    data_cfg = cfg["data_arguments"]
    hm_cfg = cfg["heatmap_arguments"]
    sample_cfg = cfg.get("sample_arguments", {})
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    if args.save_exp_code:
        hm_cfg["save_exp_code"] = args.save_exp_code

    print("Configuration:")
    for section, values in cfg.items():
        print(" [{}] {}".format(section, values))

    model = load_clam_model(args.clam_root, model_cfg, device)
    reverse_label_dict = {v: k for k, v in model_cfg["label_dict"].items()}

    process_df = pd.read_csv(data_cfg["process_list"])
    r_slide_root = os.path.join(hm_cfg["raw_save_dir"], hm_cfg["save_exp_code"])
    p_slide_root = os.path.join(hm_cfg["production_save_dir"], hm_cfg["save_exp_code"])
    os.makedirs(r_slide_root, exist_ok=True)
    os.makedirs(p_slide_root, exist_ok=True)

    # Pre-compute one global canvas scale factor so every slide in the batch
    # shares the same nominal target-magnification scale. Exact physical scale
    # still requires consistent slide mpp (see sampled_patches mpp rules).
    s_global = 1
    draw_mode = hm_cfg.get("draw_mode", "unified")
    if draw_mode == "unified":
        upsize = resolve_unified_patch_size(hm_cfg, process_df, data_cfg)
        max_px = int(hm_cfg.get("max_canvas_pixels", 100_000_000))
        import openslide as _os

        base_px_all = []
        for j in range(len(process_df)):
            sid = process_df.loc[j, "slide_id"]
            src = process_df.loc[j, data_cfg["data_dir_key"]]
            try:
                _, c, a = read_trident_h5(
                    os.path.join(data_cfg["precomputed_h5_dir"], sid + ".h5")
                )
                psl0 = int(a.get("patch_size_level0") or level0_stride(c))
                with _os.OpenSlide(
                    os.path.join(data_cfg["data_dir"][src], sid + data_cfg["slide_ext"])
                ) as sl:
                    l0 = sl.level_dimensions[0]
                bx = int(np.ceil(l0[0] / psl0))
                by = int(np.ceil(l0[1] / psl0))
                base_px_all.append(bx * by * upsize * upsize)
            except Exception as e:  # noqa: BLE001
                print("[WARN] pre-pass failed for {}: {}".format(sid, e))
        if base_px_all and max(base_px_all) > max_px:
            s_global = int(np.ceil(np.sqrt(max(base_px_all) / max_px)))
        print("  unified canvas scale factor (global) = {}".format(s_global))

    rows = []
    for i in range(len(process_df)):
        slide_id = process_df.loc[i, "slide_id"]
        label = process_df.loc[i, "label"]
        source = process_df.loc[i, data_cfg["data_dir_key"]]
        slide_path = os.path.join(
            data_cfg["data_dir"][source], slide_id + data_cfg["slide_ext"]
        )
        print("\nprocessing: {}".format(slide_path))

        h5_path = os.path.join(data_cfg["precomputed_h5_dir"], slide_id + ".h5")
        feats, coords, attrs = read_trident_h5(h5_path)
        patch_size_level0 = int(attrs.get("patch_size_level0") or level0_stride(coords))
        patch_size = int(attrs.get("patch_size", 256))
        bag_size = len(feats)

        import openslide

        slide = openslide.OpenSlide(slide_path)
        # derive the actual mpp of the sampled patches (level-0 mpp x level-0
        # stride / feature patch size); sample_size cancels out.
        mpp0_x = slide.properties.get("openslide.mpp-x")
        mpp0_y = slide.properties.get("openslide.mpp-y")
        patch_mpp_x = (
            float(mpp0_x) * patch_size_level0 / max(patch_size, 1)
            if mpp0_x
            else None
        )
        patch_mpp_y = (
            float(mpp0_y) * patch_size_level0 / max(patch_size, 1)
            if mpp0_y
            else None
        )
        print(
            "  sampled patch mpp = {}/{} um/px (level0 mpp {}/{})".format(
                patch_mpp_x, patch_mpp_y, mpp0_x, mpp0_y
            )
        )
        vis_level = hm_cfg.get("vis_level", "auto")
        if vis_level == "auto":
            vis_level = pick_extraction_level(slide, patch_size_level0, patch_size)
        vis_level = int(vis_level)
        max_px = int(hm_cfg.get("max_canvas_pixels", 100_000_000))
        cds = int(hm_cfg.get("custom_downsample", 1))

        if draw_mode == "unified":
            # Method B: unified 20x canvas, one block per TRIDENT patch.
            bx = int(np.ceil(slide.level_dimensions[0][0] / patch_size_level0))
            by = int(np.ceil(slide.level_dimensions[0][1] / patch_size_level0))
            base_px = bx * by * upsize * upsize
            s = s_global
            block = max(1, int(round(upsize / s)))
            canvas_size = (
                max(1, int(np.ceil(bx * block))),
                max(1, int(np.ceil(by * block))),
            )
            # Choose the pyramid level whose pixel count is closest to the
            # final canvas (in log2 space). The full-level background read is
            # then bounded by ~4x the canvas instead of being tied to the
            # extraction level (which can fall back to level 0 on slides
            # without a matching downsample level and exhaust RAM).
            level_px = [d[0] * d[1] for d in slide.level_dimensions]
            target_px = max(1, canvas_size[0] * canvas_size[1])
            read_level = int(
                np.argmin([abs(np.log2(px / target_px)) for px in level_px])
            )
            # Safety net: never read a full level larger than 8x the canvas
            # (covers extreme aspect ratios / unusual pyramids).
            budget_px = max(1, int(8 * target_px))
            while (
                read_level < len(slide.level_dimensions) - 1
                and level_px[read_level] > budget_px
            ):
                read_level += 1
            coord_scale = block / patch_size_level0
            canvas = slide.read_region(
                (0, 0), read_level, slide.level_dimensions[read_level]
            ).convert("RGB")
            if canvas.size != canvas_size:
                canvas = canvas.resize(canvas_size, Image.LANCZOS)
            print(
                "  draw_mode=unified: read level {} (ds {}), canvas {}x{}, block {} px, coord_scale {:.5f}".format(
                    read_level,
                    slide.level_downsamples[read_level],
                    canvas_size[0],
                    canvas_size[1],
                    block,
                    coord_scale,
                )
            )
        else:
            # Method A (legacy): draw at the TRIDENT extraction level.
            region_px = (
                slide.level_dimensions[vis_level][0]
                * slide.level_dimensions[vis_level][1]
            )
            if region_px // (cds * cds) > max_px:
                cds = int(np.ceil(np.sqrt(region_px / max_px)))
            scale = 1.0 / (slide.level_downsamples[vis_level] * cds)
            block = max(1, int(round(patch_size_level0 * scale)))
            canvas_size = tuple(
                int(np.ceil(d / cds)) for d in slide.level_dimensions[vis_level]
            )
            coord_scale = scale
            canvas = slide.read_region(
                (0, 0), vis_level, slide.level_dimensions[vis_level]
            ).convert("RGB")
            if cds > 1:
                canvas = canvas.resize(canvas_size, Image.LANCZOS)
            print(
                "  draw_mode=extraction: level {} (ds {}), canvas {}x{}, block {} px".format(
                    vis_level,
                    slide.level_downsamples[vis_level],
                    canvas_size[0],
                    canvas_size[1],
                    block,
                )
            )

        ids, preds_str, probs, A = infer_single_slide(
            model,
            torch.from_numpy(feats),
            label,
            reverse_label_dict,
            device,
            k=model_cfg["n_classes"],
        )

        mask = load_tissue_mask(
            data_cfg.get("contours_dir"), slide_id, canvas_size, coord_scale
        )

        r_slide_save = os.path.join(r_slide_root, source, slide_id)
        p_slide_save = os.path.join(p_slide_root, source, slide_id)
        os.makedirs(r_slide_save, exist_ok=True)
        os.makedirs(p_slide_save, exist_ok=True)

        with h5py.File(os.path.join(r_slide_save, slide_id + "_blockmap.h5"), "w") as f:
            f.create_dataset("attention_scores", data=A)
            f.create_dataset("coords", data=coords)

        hm_img, orig_img = draw_heatmap(
            A,
            coords,
            canvas,
            block,
            coord_scale,
            alpha=hm_cfg.get("alpha", 0.4),
            cmap=hm_cfg.get("cmap", "jet"),
            use_ref_scores=hm_cfg.get("use_ref_scores", True),
            ref_scores=A,
            tissue_mask=mask,
        )
        tag = "label_{}_pred_{}".format(label, ids[0])
        ext = hm_cfg.get("save_ext", "jpg")
        hm_name = "{}_{}_coarse.{}".format(slide_id, tag.replace(" ", "_"), ext)
        hm_img.save(os.path.join(p_slide_save, hm_name))
        if hm_cfg.get("save_orig", True):
            orig_img.save(os.path.join(p_slide_save, slide_id + "_orig." + ext))
        del hm_img, orig_img
        gc.collect()

        if hm_cfg.get("calc_fine_heatmap", False) and data_cfg.get(
            "precomputed_h5_overlap_dir"
        ):
            ov_path = os.path.join(
                data_cfg["precomputed_h5_overlap_dir"], slide_id + ".h5"
            )
            if os.path.isfile(ov_path):
                feats_ov, coords_ov, _ = read_trident_h5(ov_path)
                A_fine = attention_only(model, torch.from_numpy(feats_ov), ids[0], device)
                with h5py.File(
                    os.path.join(r_slide_save, slide_id + "_fine_blockmap.h5"), "w"
                ) as f:
                    f.create_dataset("attention_scores", data=A_fine)
                    f.create_dataset("coords", data=coords_ov)
                hm_fine, _ = draw_heatmap(
                    A_fine,
                    coords_ov,
                    canvas,
                    block,
                    coord_scale,
                    alpha=hm_cfg.get("alpha", 0.4),
                    cmap=hm_cfg.get("cmap", "jet"),
                    use_ref_scores=hm_cfg.get("use_ref_scores", True),
                    ref_scores=A,
                    tissue_mask=mask,
                )
                hm_fine.save(
                    os.path.join(
                        p_slide_save,
                        "{}_{}_fine.{}".format(slide_id, tag.replace(" ", "_"), ext),
                    )
                )
                del hm_fine
                gc.collect()
                print("  fine heatmap saved")

        for sample in sample_cfg.get("samples", []):
            if not sample.get("sample", False):
                continue
            k = int(sample.get("k", 15))
            mode = sample.get("mode", "topk")
            if mode != "topk":
                raise NotImplementedError("Only mode=topk is supported")
            sample_size = int(sample.get("sample_size", 512))
            order = np.argsort(A.flatten())[::-1][:k]
            s_coords = coords[order]
            s_scores = A.flatten()[order]
            s_dir = os.path.join(p_slide_root, "sampled_patches", tag, sample["name"])
            os.makedirs(s_dir, exist_ok=True)
            # FOV = sample_size pixels at the target magnification used for
            # features/training/heatmap, read from level 0, then resized to
            # sample_size. Physical size is identical across slides only when
            # their mpp is consistent.
            read_l0 = max(
                1, int(round(patch_size_level0 * sample_size / max(patch_size, 1)))
            )
            for idx, (s_coord, s_score) in enumerate(zip(s_coords, s_scores)):
                patch = slide.read_region(
                    tuple(s_coord), 0, (read_l0, read_l0)
                ).convert("RGB")
                if read_l0 != sample_size:
                    patch = patch.resize((sample_size, sample_size), Image.LANCZOS)
                patch_name = "{}_{}_x_{}_y_{}_a_{:.3f}.png".format(
                    idx, slide_id, int(s_coord[0]), int(s_coord[1]), s_score
                )
                patch.save(
                    os.path.join(
                        s_dir,
                        patch_name,
                    )
                )
            print("  sampled {} patches to {}".format(k, s_dir))

        slide.close()
        del canvas, mask
        gc.collect()

        row = {
            "slide_id": slide_id,
            "label": label,
            "source": source,
            "bag_size": bag_size,
            "patch_mpp_x": patch_mpp_x,
            "patch_mpp_y": patch_mpp_y,
        }
        for c in range(model_cfg["n_classes"]):
            row["Pred_{}".format(c)] = preds_str[c]
            row["p_{}".format(c)] = probs[c]
        rows.append(row)

    out_csv = os.path.join(r_slide_root, "predictions.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print("\nSaved predictions -> {}".format(out_csv))


if __name__ == "__main__":
    main()
