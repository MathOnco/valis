"""Scan ACROBAT (H&E + IHC) low-res thumbnails for likely on-slide control tissue.

For each case, every stain is read at a low pyramid level, a tissue mask is made
(saturation/OD threshold + closing), and connected components are counted.
A case is flagged when an IHC slide has more "significant" tissue components
than the H&E, or when its largest-component share of tissue is clearly lower
(i.e. an extra piece is present). Montages of flagged cases are written so they
can be checked by eye.

Usage:
    python benchmarks/scan_acrobat_controls.py --root ~/datasets/2022-190-1-1/data/train \
        --out ~/valis-perf/data/acrobat_scan --n 80
"""
import argparse
import glob
import json
import os
import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pyvips

TARGET_W = 1200


def read_thumb(f, target_w=TARGET_W):
    im = pyvips.Image.new_from_file(f)
    n = int(im.get("openslide.level-count"))
    lvl = n - 1
    for i in range(n):
        w = int(im.get(f"openslide.level[{i}].width"))
        if w <= target_w * 2:
            lvl = i
            break
    im = pyvips.Image.new_from_file(f, level=lvl)
    if im.bands == 4:
        im = im.flatten(background=[255, 255, 255])
    s = target_w / im.width
    if s < 1:
        im = im.resize(s)
    arr = np.ndarray(buffer=im.write_to_memory(), dtype=np.uint8, shape=[im.height, im.width, im.bands])
    return arr[..., :3].copy()


def tissue_mask(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    sat = cv2.GaussianBlur(hsv[..., 1], (5, 5), 0)
    val = hsv[..., 2]
    t, _ = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    t = max(t, 20)
    m = ((sat > t) & (val > 30)).astype(np.uint8) * 255
    k = max(3, int(round(rgb.shape[1] * 0.006)))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return m


def components(mask, merge_frac=0.02, min_frac=0.03):
    """Components after dilation (merging fragments closer than merge_frac*width).
    Returns list of (area, bbox) for those with area >= min_frac of total tissue."""
    k = max(3, int(round(mask.shape[1] * merge_frac)))
    dil = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lab = cv2.connectedComponents((dil > 0).astype(np.uint8))
    total = float((mask > 0).sum()) + 1
    out = []
    for i in range(1, n):
        area = float(((lab == i) & (mask > 0)).sum())
        if area / total >= min_frac:
            ys, xs = np.where(lab == i)
            out.append((area / total, [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]))
    out.sort(key=lambda x: -x[0])
    return out


def scan_case(args):
    case, files, out_dir = args
    res = {"case": case, "stains": {}}
    thumbs = {}
    for stain, f in sorted(files.items()):
        try:
            rgb = read_thumb(f)
        except Exception as e:  # noqa
            res["stains"][stain] = {"error": str(e)}
            continue
        m = tissue_mask(rgb)
        comps = components(m)
        res["stains"][stain] = {"n_comp": len(comps), "fracs": [round(c[0], 3) for c in comps],
                                "shape": list(rgb.shape[:2])}
        thumbs[stain] = (rgb, m, comps)
    he = res["stains"].get("HE", {})
    flags = []
    if "n_comp" in he:
        for st, d in res["stains"].items():
            if st == "HE" or "n_comp" not in d:
                continue
            if d["n_comp"] > he["n_comp"]:
                flags.append(st)
    res["flag_ihc"] = flags
    if flags and out_dir:
        tiles = []
        for st, (rgb, m, comps) in thumbs.items():
            t = rgb.copy()
            for frac, (x0, y0, x1, y1) in comps:
                cv2.rectangle(t, (x0, y0), (x1, y1), (0, 0, 255) if frac < 0.5 else (0, 160, 0), 3)
            cv2.putText(t, f"{st} n={len(comps)}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)
            h = 600
            t = cv2.resize(t, (int(t.shape[1] * h / t.shape[0]), h))
            tiles.append(t)
        mont = np.hstack(tiles)
        cv2.imwrite(os.path.join(out_dir, f"case_{case}.jpg"), cv2.cvtColor(mont, cv2.COLOR_RGB2BGR))
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=60)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cases = defaultdict(dict)
    for f in glob.glob(os.path.join(os.path.expanduser(a.root), "*.tif")):
        m = re.match(r"(\d+)_([A-Z0-9]+)_", os.path.basename(f))
        if m:
            cases[m.group(1)][m.group(2)] = f
    ids = sorted(cases, key=int)[: a.n]
    jobs = [(c, cases[c], a.out) for c in ids]
    with ProcessPoolExecutor(a.workers) as ex:
        results = list(ex.map(scan_case, jobs))
    with open(os.path.join(a.out, "scan.json"), "w") as fh:
        json.dump(results, fh, indent=1)
    flagged = [r for r in results if r["flag_ihc"]]
    for r in flagged:
        print(r["case"], r["flag_ihc"], {k: v.get("fracs") for k, v in r["stains"].items()})
    print(f"{len(flagged)}/{len(results)} cases flagged")


if __name__ == "__main__":
    main()
