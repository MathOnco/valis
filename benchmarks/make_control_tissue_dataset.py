"""Build a synthetic "on-slide control tissue" test set from the IHC example.

Each variant is a copy of ``examples/example_datasets/ihc`` in which one or more
slides get an extra foreign tissue piece pasted beside the main tissue on a
background-coloured canvas. The main tissue is never resampled: it is copied
1:1 at an integer offset, so the ground-truth transform of the main tissue is
the clean-run transform shifted by that offset (written to ``meta.json``).

Foreign pieces:
  * ``he``  - a blob cut from an H&E TCGA slide (different stain / tissue)
  * ``dab`` - a blob cut from the TCGA H&E, recoloured to a DAB-like brown, rotated 90 degrees
  * ``ctrl`` - the same H&E block "sectioned" several times (small rotation /
    crop jitter), placed on several slides, i.e. controls that resemble each
    other but are absent from one slide (the hard real-world case).

Usage (server):
    PYTHONPATH=. python benchmarks/make_control_tissue_dataset.py \
        --src examples/example_datasets/ihc --he ~/TCGA-...svs --out ~/valis-perf/data/control
"""
import argparse
import json
import os
import shutil

import cv2
import numpy as np
import pyvips

from valis import slide_io

# name -> list of (slide, source, area_frac, side, seed)
VARIANTS = {
    "he15_R": [("ihc_2", "he", 0.15, "right", 1)],
    "he40_L": [("ihc_2", "he", 0.40, "left", 2)],
    "he80_R": [("ihc_2", "he", 0.80, "right", 3)],
    "dab40_B": [("ihc_1", "dab", 0.40, "bottom", 4)],
    "two_he80L_dab40R": [("ihc_1", "he", 0.80, "left", 5), ("ihc_4", "dab", 0.40, "right", 6)],
    "ctrl4_40R": [("ihc_1", "ctrl", 0.40, "right", 7), ("ihc_2", "ctrl", 0.40, "right", 8),
                  ("ihc_4", "ctrl", 0.40, "right", 9), ("ihc_5", "ctrl", 0.40, "right", 10)],
    "ctrl4_80L": [("ihc_1", "ctrl", 0.80, "left", 11), ("ihc_2", "ctrl", 0.80, "left", 12),
                  ("ihc_3", "ctrl", 0.80, "left", 13), ("ihc_4", "ctrl", 0.80, "left", 14)],
}


def vips2np(im):
    if im.bands == 4:
        im = im.flatten(background=[255, 255, 255])
    return np.ndarray(buffer=im.write_to_memory(), dtype=np.uint8,
                      shape=[im.height, im.width, im.bands])[..., :3].copy()


def tissue_mask(rgb):
    od = -np.log10(np.clip(rgb.astype(np.float32) / 255, 1e-3, 1)).mean(axis=2)
    m = (od > 0.08).astype(np.uint8)
    k = max(3, rgb.shape[1] // 150)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    keep = np.zeros_like(m)
    if n > 1:
        big = stats[1:, cv2.CC_STAT_AREA].max()
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] > 0.01 * big:
                keep[lab == i] = 1
    return keep


def bg_color(rgb, mask):
    border = np.concatenate([rgb[:20].reshape(-1, 3), rgb[-20:].reshape(-1, 3),
                             rgb[:, :20].reshape(-1, 3), rgb[:, -20:].reshape(-1, 3)])
    lum = border.mean(axis=1)
    # brightest half of the border is slide background (borders can contain black margins)
    sel = border[lum >= np.percentile(lum, 50)]
    return np.median(sel, axis=0).astype(np.uint8)


def blob_mask(h, w, rng):
    """Irregular blob filling most of an h x w box."""
    t = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    r = 1 + 0.15 * sum(rng.normal() * np.sin(k * t + rng.uniform(0, 6.28)) for k in range(2, 5))
    xs = (w / 2 + 0.48 * w * r * np.cos(t)).astype(np.int32)
    ys = (h / 2 + 0.48 * h * r * np.sin(t)).astype(np.int32)
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.stack([xs, ys], 1)], 1)
    return m


def cut_piece(src_rgb, target_area, rng, rot_deg=0.0, jitter=0.0, base_seed=None):
    """Cut a tissue blob from src_rgb and scale it so its tissue area == target_area."""
    srng = np.random.default_rng(base_seed) if base_seed is not None else rng
    H, W = src_rgb.shape[:2]
    bh, bw = int(H * 0.45), int(W * 0.45)
    y0 = int(srng.uniform(0.1, 0.45) * H + jitter * rng.normal() * H)
    x0 = int(srng.uniform(0.1, 0.45) * W + jitter * rng.normal() * W)
    y0, x0 = np.clip(y0, 0, H - bh), np.clip(x0, 0, W - bw)
    crop = src_rgb[y0:y0 + bh, x0:x0 + bw]
    m = blob_mask(bh, bw, srng) & tissue_mask(crop)
    if rot_deg:
        M = cv2.getRotationMatrix2D((bw / 2, bh / 2), rot_deg, 1.0)
        crop = cv2.warpAffine(crop, M, (bw, bh), borderValue=(255, 255, 255))
        m = cv2.warpAffine(m, M, (bw, bh), flags=cv2.INTER_NEAREST)
    s = np.sqrt(target_area / max(m.sum(), 1))
    crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    m = cv2.resize(m, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_NEAREST)
    ys, xs = np.where(m)
    return crop[ys.min():ys.max() + 1, xs.min():xs.max() + 1], m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def paste(main_rgb, piece, pmask, side, rng):
    H, W = main_rgb.shape[:2]
    mm = tissue_mask(main_rgb)
    bg = bg_color(main_rgb, mm)
    ph, pw = piece.shape[:2]
    gap = int(0.04 * max(H, W))
    if side in ("left", "right"):
        cw, ch = W + pw + 2 * gap, max(H, ph + 2 * gap)
        off = (pw + 2 * gap if side == "left" else 0, (ch - H) // 2)
        py = int(rng.uniform(0.2, 0.8) * (ch - ph))
        pos = (gap, py) if side == "left" else (W + gap, py)
    else:
        cw, ch = max(W, pw + 2 * gap), H + ph + 2 * gap
        off = ((cw - W) // 2, ph + 2 * gap if side == "top" else 0)
        px = int(rng.uniform(0.2, 0.8) * (cw - pw))
        pos = (px, gap) if side == "top" else (px, H + gap)
    canvas = np.empty((ch, cw, 3), np.uint8)
    canvas[:] = bg
    # mild noise so the canvas extension is not perfectly flat
    noise = rng.normal(0, 2.0, canvas.shape)
    canvas = np.clip(canvas + noise, 0, 255).astype(np.uint8)
    canvas[off[1]:off[1] + H, off[0]:off[0] + W] = main_rgb
    a = cv2.GaussianBlur(pmask.astype(np.float32), (5, 5), 0)[..., None]
    reg = canvas[pos[1]:pos[1] + ph, pos[0]:pos[0] + pw].astype(np.float32)
    canvas[pos[1]:pos[1] + ph, pos[0]:pos[0] + pw] = (a * piece + (1 - a) * reg).astype(np.uint8)
    return canvas, off, (pos[0], pos[1], pw, ph)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", default="examples/example_datasets/ihc")
    p.add_argument("--he", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    files = {f.split(".")[0]: os.path.join(a.src, f) for f in sorted(os.listdir(a.src)) if f.endswith(".tiff")}
    imgs = {k: vips2np(pyvips.Image.new_from_file(f)) for k, f in files.items()}
    areas = {k: int(tissue_mask(v).sum()) for k, v in imgs.items()}
    he = pyvips.Image.thumbnail(os.path.expanduser(a.he), 3000)
    he_rgb = vips2np(he)
    # DAB-like recolouring of the (foreign) H&E tissue: a different stain *and* a different tissue
    od = -np.log10(np.clip(he_rgb.astype(np.float32) / 255, 1e-3, 1)).mean(axis=2, keepdims=True)
    dab_vec = np.array([0.27, 0.57, 0.78], np.float32)
    dab_rgb = (255 * 10 ** (-od * 2.2 * dab_vec / dab_vec.mean() * 0.6)).clip(0, 255).astype(np.uint8)
    dab_rgb = np.rot90(dab_rgb).copy()

    os.makedirs(a.out, exist_ok=True)
    clean_dir = os.path.join(a.out, "clean")
    os.makedirs(clean_dir, exist_ok=True)
    for k, f in files.items():
        shutil.copy(f, os.path.join(clean_dir, os.path.basename(f)))

    all_meta = {}
    for vname, mods in VARIANTS.items():
        vdir = os.path.join(a.out, vname)
        if os.path.exists(vdir):
            shutil.rmtree(vdir)
        os.makedirs(vdir)
        meta = {k: {"offset_xy": [0, 0], "modified": False} for k in files}
        modded = {m[0] for m in mods}
        for k, f in files.items():
            if k not in modded:
                shutil.copy(f, os.path.join(vdir, os.path.basename(f)))
        for k, src, frac, side, seed in mods:
            rng = np.random.default_rng(seed)
            target = frac * areas[k]
            if src == "he":
                piece, pm = cut_piece(he_rgb, target, rng)
            elif src == "dab":
                piece, pm = cut_piece(dab_rgb, target, rng)
            else:  # ctrl: same block, different "sections"
                piece, pm = cut_piece(he_rgb, target, rng, rot_deg=rng.uniform(-8, 8), jitter=0.01, base_seed=999)
            canvas, off, pbox = paste(imgs[k], piece, pm, side, rng)
            reader = slide_io.get_slide_reader(files[k])(files[k])
            vimg = pyvips.Image.new_from_memory(canvas.tobytes(), canvas.shape[1], canvas.shape[0], 3, "uchar")
            xml = slide_io.update_xml_for_new_img(vimg, reader, pixel_physical_size_xyu=reader.metadata.pixel_physical_size_xyu)
            slide_io.save_ome_tiff(vimg, os.path.join(vdir, os.path.basename(files[k])), ome_xml=xml.to_xml(), pyramid=False)  # pyramid=True gives dark sub-levels here
            meta[k] = {"offset_xy": [int(off[0]), int(off[1])], "modified": True, "source": src,
                       "area_frac": frac, "side": side, "piece_xywh": [int(v) for v in pbox]}
            cv2.imwrite(os.path.join(a.out, f"{vname}_{k}_thumb.jpg"),
                        cv2.cvtColor(cv2.resize(canvas, None, fx=0.15, fy=0.15), cv2.COLOR_RGB2BGR))
        with open(os.path.join(vdir, "..", f"{vname}_meta.json"), "w") as fh:
            json.dump(meta, fh, indent=1)
        all_meta[vname] = meta
    with open(os.path.join(a.out, "meta.json"), "w") as fh:
        json.dump(all_meta, fh, indent=1)
    print(json.dumps(all_meta, indent=1))


if __name__ == "__main__":
    main()
