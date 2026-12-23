"""Benchmark + pixel-equality check for SlideScoreSlideReader against the local mock.

Runs against whatever ``valis`` is on PYTHONPATH, so the same script measures the old
and the new reader:

    PYTHONPATH=<checkout> python benchmarks/bench_slidescore_reads.py --root MOCKROOT \
        --out result.json [--latency-ms 30 100] [--reader-kwargs '{"max_workers": 16}']

    python benchmarks/bench_slidescore_reads.py --compare old.json new.json

For every image and level it records cold full-read time (fresh reader), warm re-read
time (same reader), HTTP tile requests, and md5 of the returned pixels. It also
hashes a fixed set of partial ``xywh`` reads (interior, tile-aligned, edges, partly
and fully outside the level) so outputs can be compared across implementations.
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import slidescore_mock as sm  # noqa: E402


def _md5(a):
    return hashlib.md5(np.ascontiguousarray(a).tobytes()).hexdigest() + f":{a.shape}:{a.dtype}"


def partial_windows(w, h, ts=256):
    """Deterministic xywh windows at a level of size (w, h)."""
    wins = [
        (0, 0, 100, 80),                     # top-left corner, inside first tile
        (ts - 10, ts - 10, 40, 30),          # straddles a 4-tile corner
        (ts, ts, ts, ts),                    # exactly one aligned tile
        (w // 3, h // 4, 777, 513),          # interior, unaligned
        (w - 50, h - 40, 200, 200),          # bottom-right edge, partly outside
        (w - 300, 10, 300, 300),             # right edge, exact fit
        (-20, -30, 120, 90),                 # partly outside top-left
        (w + 10, h + 10, 50, 50),            # fully outside
        (0, 0, w, h),                        # whole level via xywh
        (5, 7, w - 5, h - 7),                # nearly whole, offset
    ]
    return [tuple(int(v) for v in win) for win in wins]


def _levels(W, H, min_valis_level, max_level, args):
    out = []
    for lv in range(min_valis_level, max_level + 1):
        d = max(W // 2 ** lv, H // 2 ** lv)
        if args.min_dim <= d <= args.max_dim:
            out.append(lv)
    return out


def _bench_image(args, result, lat, image_id, W, H, ts, levels, new_reader, stats, reset):
    for lv in levels:
        reader = new_reader()
        reset()
        t0 = time.perf_counter()
        img = reader.slide2image(level=lv)
        cold = time.perf_counter() - t0
        n_cold = stats()["tiles"]
        t0 = time.perf_counter()
        img2 = reader.slide2image(level=lv)
        warm = time.perf_counter() - t0
        st = stats()
        assert _md5(img) == _md5(img2)
        rec = {"latency_ms": lat, "image_id": image_id, "level": lv,
               "shape": list(img.shape), "cold_s": round(cold, 3), "warm_s": round(warm, 3),
               "cold_requests": n_cold, "warm_requests": st["tiles"] - n_cold,
               "connections": st.get("connections"), "max_inflight": st.get("max_inflight")}
        result["runs"].append(rec)
        print(json.dumps(rec), flush=True)
        if lat == args.latency_ms[0]:
            result["hashes"][f"{image_id}/L{lv}/full"] = _md5(img)
            lw, lh = img.shape[1], img.shape[0]
            for win in partial_windows(lw, lh, ts):
                p = reader.slide2image(level=lv, xywh=win)
                result["hashes"][f"{image_id}/L{lv}/{win}"] = _md5(p)
        if hasattr(reader, "close"):
            reader.close()


def run(args):
    rk = json.loads(args.reader_kwargs)
    result = {"label": args.label, "root": args.root, "reader_kwargs": rk, "runs": [], "hashes": {}}
    if args.slidescore_images:
        import ss_real
        ss_real.install_counters()
        result["root"] = f"slidescore study {args.slidescore_study}"
        args.latency_ms = ["real"]
        ids = [int(x) for x in args.slidescore_images.split(",")]
        for iid in ids:
            def new_reader(iid=iid):
                return list(ss_real.make_real_readers([iid], args.slidescore_study,
                                                      reader_kwargs=rk).values())[0]
            r0 = new_reader()
            m = r0._get_image_metadata()
            W, H, ts = m["level0Width"], m["level0Height"], m.get("osdTileSize", 256)
            max_level = int(math.ceil(math.log2(max(W, H))))

            def stats():
                c = ss_real.snapshot()
                return {"tiles": c["tile_requests"], "connections": c["new_connections"]}
            _bench_image(args, result, "real", iid, W, H, ts, _levels(W, H, 0, max_level, args),
                         new_reader, stats, ss_real.reset_counters)
    else:
        index = sm.load_index(args.root)
        for lat in args.latency_ms:
            with sm.MockServerProcess(args.root, latency_ms=lat) as srv:
                for image_id, info in index.items():
                    W, H = info["width"], info["height"]
                    max_level = info["max_level"]
                    levels = _levels(W, H, max_level - info["stored_max_level"], max_level, args)

                    def new_reader(image_id=image_id):
                        readers = sm.make_readers(args.root, srv.base, rk)
                        return [r for r in readers.values() if r.image_id == image_id][0]
                    _bench_image(args, result, lat, image_id, W, H, info["tile_size"], levels,
                                 new_reader, srv.stats, srv.reset)
    tot = {}
    for r in result["runs"]:
        t = tot.setdefault(str(r["latency_ms"]), {"cold_s": 0, "warm_s": 0, "cold_requests": 0,
                                                  "warm_requests": 0})
        for k in t:
            t[k] = round(t[k] + r[k], 3)
    result["totals_by_latency"] = tot
    print(json.dumps(tot, indent=2))
    with open(args.out, "w") as fh:
        json.dump(result, fh, indent=2)


def compare(a_f, b_f):
    a, b = json.load(open(a_f)), json.load(open(b_f))
    ha, hb = a["hashes"], b["hashes"]
    keys = sorted(set(ha) | set(hb))
    bad = [k for k in keys if ha.get(k) != hb.get(k)]
    print(f"{len(keys)} reads compared, {len(bad)} differ")
    for k in bad[:30]:
        print("  DIFF", k, ha.get(k), hb.get(k))
    for lat in a.get("totals_by_latency", {}):
        print(lat, "ms:", a["label"], a["totals_by_latency"][lat], "|", b["label"],
              b.get("totals_by_latency", {}).get(lat))
    return 1 if bad else 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root")
    p.add_argument("--out")
    p.add_argument("--label", default="run")
    p.add_argument("--latency-ms", type=float, nargs="+", default=[30.0, 100.0])
    p.add_argument("--min-dim", type=int, default=512)
    p.add_argument("--max-dim", type=int, default=8192)
    p.add_argument("--reader-kwargs", default="{}")
    p.add_argument("--compare", nargs=2)
    p.add_argument("--slidescore-images", default=None,
                   help="comma-separated image ids on the real server (read-only) instead of the mock")
    p.add_argument("--slidescore-study", type=int, default=3)
    args = p.parse_args()
    if args.compare:
        sys.exit(compare(*args.compare))
    run(args)


if __name__ == "__main__":
    main()
