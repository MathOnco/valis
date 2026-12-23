"""Full Valis.register() with every slide read through SlideScoreSlideReader + mock server.

    PYTHONPATH=<checkout> python benchmarks/bench_slidescore_register.py --root MOCKROOT \
        --out DIR --label tag [--latency-ms 30] [--reader-kwargs '{}']

``--src`` defaults to the directory of the original slides recorded in the mock index;
``register(reader_dict=...)`` maps each of them to a SlideScoreSlideReader serving the
mock copy, so every pixel VALIS reads goes over HTTP. Reports total time, per-stage
times, tile requests and the list of (level, xywh) reads. Also reports, per slide, how
many tiles convert_imgs' level choice (``levels_in_range[0] - 1``) costs versus one
level smaller (``levels_in_range[0]``).
"""
import argparse
import json
import math
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import slidescore_mock as sm  # noqa: E402
import bench_register as br  # noqa: E402

try:  # production libvips has no OpenSlide loader; match it
    import pyvips
    pyvips.operation_block_set("VipsForeignLoadOpenslide", True)
except Exception:
    pass


def n_tiles(w, h, ts):
    return int(math.ceil(w / ts) * math.ceil(h / ts))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--src", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--label", default="run")
    p.add_argument("--latency-ms", type=float, default=30.0)
    p.add_argument("--reader-kwargs", default="{}")
    p.add_argument("--valis-kwargs", default="{}")
    args = p.parse_args()

    if os.path.exists(args.out):
        shutil.rmtree(args.out)
    os.makedirs(args.out)
    index = sm.load_index(args.root)
    src = args.src or os.path.dirname(next(iter(index.values()))["src"])

    from valis import registration, slide_io
    br.instrument()

    reads = []
    orig = slide_io.SlideScoreSlideReader.slide2image

    def logged(self, level=0, xywh=None, *a, **kw):
        t0 = time.perf_counter()
        out = orig(self, level=level, xywh=xywh, *a, **kw)
        reads.append({"image_id": self.image_id, "level": int(level),
                      "xywh": None if xywh is None else [int(v) for v in xywh],
                      "shape": list(out.shape), "s": round(time.perf_counter() - t0, 3)})
        return out

    slide_io.SlideScoreSlideReader.slide2image = logged

    extra = json.loads(args.valis_kwargs)
    with sm.MockServerProcess(args.root, latency_ms=args.latency_ms) as srv:
        readers = sm.make_readers(args.root, srv.base, json.loads(args.reader_kwargs))
        srv.reset()
        t0 = time.perf_counter()
        reg = registration.Valis(src, args.out, name="bench", **extra)
        rigid, non_rigid, error_df = reg.register(reader_dict=readers)
        total = time.perf_counter() - t0
        stats = srv.stats()

        # convert_imgs level choice vs one level smaller
        lvl_report = []
        for r in readers.values():
            dims = r.metadata.slide_dimensions
            ts = r._get_image_metadata().get("osdTileSize", 256)
            in_range = [i for i, d in enumerate(dims) if max(d) <= reg.max_image_dim_px]
            if not in_range:
                continue
            used = max(in_range[0] - 1, 0)
            alt = in_range[0]
            lvl_report.append({"image_id": r.image_id, "max_image_dim_px": int(reg.max_image_dim_px),
                               "used_level": used, "used_wh": [int(v) for v in dims[used]],
                               "used_tiles": n_tiles(*dims[used], ts),
                               "alt_level": alt, "alt_wh": [int(v) for v in dims[alt]],
                               "alt_tiles": n_tiles(*dims[alt], ts)})
    try:
        registration.kill_jvm()
    except Exception:
        pass

    metrics = {}
    for c in [c for c in error_df.columns if c.endswith("_D") or c.endswith("rTRE")]:
        s = error_df[c].dropna()
        if len(s):
            metrics[c] = float(s.median())
    result = {"label": args.label, "src": src, "latency_ms": args.latency_ms,
              "reader_kwargs": json.loads(args.reader_kwargs), "total_s": round(total, 2),
              "server": stats, "n_reads": len(reads),
              "read_s": round(sum(r["s"] for r in reads), 2),
              "stages_s": {k: round(v, 2) for k, v in sorted(br.STAGE_TIMES.items(), key=lambda kv: -kv[1])},
              "metrics": metrics, "convert_imgs_levels": lvl_report, "reads": reads}
    with open(os.path.join(args.out, "bench_result.json"), "w") as fh:
        json.dump(result, fh, indent=2)
    short = {k: v for k, v in result.items() if k != "reads"}
    print(json.dumps(short, indent=2))


if __name__ == "__main__":
    main()
