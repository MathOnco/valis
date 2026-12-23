"""Write downsampled single-level OME-TIFF copies of ACROBAT cases (H&E + IHC).

The original ACROBAT .tif files are read with libvips' TIFF loader (OpenSlide
blocked, as in production). Optionally, boxes given in --blank (fractions of
the image) are painted with the slide's background colour, giving a
"control removed" reference version of a case.

    python benchmarks/make_acrobat_subset.py --root ~/datasets/2022-190-1-1/data/train \
        --out ~/valis-perf/data/acrobat_ds --cases 0 2 5 [--blank blank.json] [--width 5000]

blank.json: {"0": {"ER": [[x0, y0, x1, y1], ...], ...}, ...} (fractions of width/height)
"""
import argparse
import glob
import json
import os
import re

import numpy as np
import pyvips

pyvips.operation_block_set("VipsForeignLoadOpenslide", True)

from valis import slide_io  # noqa: E402


def read_level(f, target_w):
    pages = []
    for p in range(20):
        try:
            im = pyvips.Image.new_from_file(f, page=p)
        except pyvips.Error:
            break
        pages.append(im)
    full_w = pages[0].width
    # pyramid pages have the same aspect ratio as page 0 (skip thumbnail/label/macro)
    ar = pages[0].height / pages[0].width
    cands = [im for im in pages if abs(im.height / im.width - ar) < 0.01 and im.width >= target_w]
    im = min(cands, key=lambda x: x.width)
    s = target_w / im.width
    if im.bands == 4:
        im = im.flatten(background=[255, 255, 255])
    im = im[:3].resize(s) if s < 1 else im[:3]
    mpp = 1000.0 / pages[0].xres * full_w / im.width if pages[0].xres > 1 else None  # xres in px/mm
    arr = np.ndarray(buffer=im.write_to_memory(), dtype=np.uint8, shape=[im.height, im.width, 3]).copy()
    return arr, mpp


def save(arr, dst, mpp):
    h, w = arr.shape[:2]
    v = pyvips.Image.new_from_memory(arr.tobytes(), w, h, 3, "uchar")
    xml = slide_io.create_ome_xml((w, h, 1, 3, 1), "uint8", is_rgb=True,
                                  pixel_physical_size_xyu=(mpp, mpp, "\u00B5m") if mpp else None)
    slide_io.save_ome_tiff(v, dst, ome_xml=xml.to_xml(), pyramid=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--cases", nargs="+", required=True)
    p.add_argument("--width", type=int, default=5000)
    p.add_argument("--blank", default=None)
    a = p.parse_args()
    blank = json.load(open(a.blank)) if a.blank else {}
    for c in a.cases:
        files = sorted(glob.glob(os.path.join(os.path.expanduser(a.root), f"{c}_*.tif")))
        for f in files:
            stain = re.match(rf"{c}_([A-Z0-9]+)_", os.path.basename(f)).group(1)
            arr, mpp = read_level(f, a.width)
            d = os.path.join(a.out, f"c{c}")
            os.makedirs(d, exist_ok=True)
            dst = os.path.join(d, f"{c}_{stain}.ome.tiff")
            if not os.path.exists(dst):
                save(arr, dst, mpp)
            boxes = blank.get(str(c), {}).get(stain)
            db = os.path.join(a.out, f"c{c}_blank")
            os.makedirs(db, exist_ok=True)
            dstb = os.path.join(db, f"{c}_{stain}.ome.tiff")
            if boxes:
                h, w = arr.shape[:2]
                lum = arr.mean(axis=2)
                bg = np.median(arr[lum > np.percentile(lum, 70)], axis=0).astype(np.uint8)
                arr = arr.copy()
                for x0, y0, x1, y1 in boxes:
                    arr[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = bg
                save(arr, dstb, mpp)
            elif not os.path.exists(dstb):
                os.link(dst, dstb) if os.path.exists(dst) else None
            print(c, stain, arr.shape, mpp)


if __name__ == "__main__":
    main()
