"""Compare a registration run on a control-tissue variant with the clean run.

For every ordered slide pair (A, B), points sampled on A's main tissue (clean
image coordinates, level 0) are mapped to B with the clean registrar and with
the variant registrar (points shifted by the paste offsets from meta.json).
The pixel distance between the two mapped positions (in B's level-0 clean
coordinates) measures how far the variant's transform deviates from the clean
one, independent of reference choice / crop.

Usage:
    PYTHONPATH=. python benchmarks/eval_control_tissue.py --clean RUN_DIR --run RUN_DIR \
        --meta ~/valis-perf/data/control/<variant>_meta.json --clean-src ~/valis-perf/data/control/clean
Run dirs are bench_register.py --out dirs (registrar in <dir>/bench/data/bench_registrar.pickle).
"""
import argparse
import json
import os
import sys

import numpy as np


def load(run_dir):
    from valis import registration
    return registration.load_registrar(os.path.join(run_dir, "bench", "data", "bench_registrar.pickle"))


def tissue_points(src_f, n=400, seed=0):
    import pyvips
    sys.path.insert(0, os.path.dirname(__file__))
    from make_control_tissue_dataset import tissue_mask, vips2np
    rgb = vips2np(pyvips.Image.new_from_file(src_f))
    m = tissue_mask(rgb)
    ys, xs = np.where(m > 0)
    idx = np.random.default_rng(seed).choice(len(xs), size=min(n, len(xs)), replace=False)
    return np.stack([xs[idx], ys[idx]], 1).astype(float)


def compare(clean, run, meta, clean_src):
    names = sorted(clean.slide_dict.keys())
    off = {k: np.array(meta.get(k, {}).get("offset_xy", [0, 0]), float) for k in names}
    mod = {k for k in names if meta.get(k, {}).get("modified")}
    pts = {k: tissue_points(clean.slide_dict[k].src_f if os.path.exists(clean.slide_dict[k].src_f)
                            else os.path.join(clean_src, os.path.basename(clean.slide_dict[k].src_f))) for k in names}
    out = {"rigid": {}, "non_rigid": {}}
    for nr_key, nr in (("rigid", False), ("non_rigid", True)):
        for a in names:
            for b in names:
                if a == b:
                    continue
                ca, cb = clean.slide_dict[a], clean.slide_dict[b]
                ra, rb = run.slide_dict[a], run.slide_dict[b]
                q_c = ca.warp_xy_from_to(pts[a], cb, non_rigid=nr)
                q_r = ra.warp_xy_from_to(pts[a] + off[a], rb, non_rigid=nr) - off[b]
                d = np.linalg.norm(q_c - q_r, axis=1)
                out[nr_key][f"{a}->{b}"] = float(np.median(d))
    summ = {}
    for k, v in out.items():
        vals = np.array(list(v.values()))
        inv = np.array([d for p, d in v.items() if set(p.split("->")) & mod]) if mod else vals
        summ[k] = {"median_px": float(np.median(vals)), "max_px": float(vals.max()),
                   "median_px_modified_pairs": float(np.median(inv)), "max_px_modified_pairs": float(inv.max())}
    return summ, out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clean", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--meta", default=None)
    p.add_argument("--clean-src", default=None)
    p.add_argument("--json-out", default=None)
    a = p.parse_args()
    meta = json.load(open(os.path.expanduser(a.meta))) if a.meta else {}
    clean, run = load(a.clean), load(a.run)
    summ, pairs = compare(clean, run, meta, a.clean_src)
    res = {"run": a.run, "clean": a.clean, "summary": summ, "pairs": pairs}
    try:
        res["bench"] = json.load(open(os.path.join(a.run, "bench_result.json")))["metrics"]
    except Exception:
        pass
    print(json.dumps(res["summary"]))
    jf = a.json_out or os.path.join(a.run, "control_eval.json")
    json.dump(res, open(jf, "w"), indent=1)


if __name__ == "__main__":
    main()
