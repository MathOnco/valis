"""Benchmark VALIS registration: per-stage wall time + accuracy metrics.

Usage (from a repo/worktree root):

    PYTHONPATH=. python benchmarks/bench_register.py \
        --src examples/example_datasets/ihc --out /tmp/bench_<name> [--profile] [--label x]

    # slides on a SlideScore server, read like production (SlideScoreSlideReader)
    PYTHONPATH=. python benchmarks/bench_register.py --slidescore-images 103,104 \
        --slidescore-study 3 --slidescore-host https://<server> \
        --slidescore-key-file <file with API key> --out /tmp/bench_<name>

Writes <out>/bench_result.json with stage timings and registration error
columns from the summary dataframe, so speedups can be checked for accuracy
regressions. The output directory is deleted first if it exists.
"""
import argparse
import cProfile
import functools
import io
import json
import os
import pstats
import shutil
import sys
import time

import pyvips

# Production libvips is built without OpenSlide; libvips' OpenSlide loader
# rejects the TIFF-only options valis passes, so block it to match production.
try:
    pyvips.operation_block_set("VipsForeignLoadOpenslide", True)
except Exception:
    pass

STAGE_TIMES = {}


def _timed(cls, name, label=None):
    fn = getattr(cls, name)
    key = label or f"{cls.__name__}.{name}"

    @functools.wraps(fn)
    def wrapper(*a, **kw):
        t0 = time.perf_counter()
        try:
            return fn(*a, **kw)
        finally:
            STAGE_TIMES[key] = STAGE_TIMES.get(key, 0.0) + time.perf_counter() - t0

    setattr(cls, name, wrapper)


def instrument():
    from valis import registration, serial_rigid, serial_non_rigid

    for name in ["convert_imgs", "process_imgs", "rigid_register", "non_rigid_register",
                 "measure_error", "prep_images_for_large_non_rigid_registration",
                 "create_non_rigid_reg_mask", "draw_matches"]:
        if hasattr(registration.Valis, name):
            _timed(registration.Valis, name)
    R = serial_rigid.SerialRigidRegistrar
    for name in ["generate_img_obj_list", "match_imgs", "match_sorted_imgs", "rematch",
                 "align_to_prev_check_reflections", "align_to_prev", "optimize", "finalize", "sort"]:
        if hasattr(R, name):
            _timed(R, name)
    NR = serial_non_rigid.SerialNonRigidRegistrar
    for name in ["generate_non_rigid_obj_list", "register_serial", "register_to_ref", "register", "summarize"]:
        if hasattr(NR, name):
            _timed(NR, name)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", default="examples/example_datasets/ihc")
    p.add_argument("--out", required=True)
    p.add_argument("--label", default="run")
    p.add_argument("--profile", action="store_true", help="also dump cProfile top-60 by cumtime")
    p.add_argument("--valis-kwargs", default="{}", help="JSON dict of extra Valis(...) kwargs")
    p.add_argument("--slidescore-images", default=None,
                   help="comma-separated SlideScore image ids; reads via SlideScoreSlideReader like production")
    p.add_argument("--slidescore-study", type=int, default=3)
    p.add_argument("--slidescore-host", default=os.environ.get("SLIDESCORE_HOST"),
                   help="SlideScore server URL (default: $SLIDESCORE_HOST)")
    p.add_argument("--slidescore-key-file", default=os.environ.get("SLIDESCORE_KEY_FILE"),
                   help="file containing the SlideScore API key (default: $SLIDESCORE_KEY_FILE)")
    p.add_argument("--non-rigid", default=None,
                   help="non-rigid registrar: deepflow[:flow_scale] or dis[:preset[:flow_scale]], "
                        "e.g. deepflow:0.5 or dis:medium")
    p.add_argument("--reader", default=None, help="force a slide_io reader class, e.g. BioFormatsSlideReader")
    args = p.parse_args()
    if args.slidescore_images and not (args.slidescore_host and args.slidescore_key_file):
        p.error("--slidescore-images needs --slidescore-host and --slidescore-key-file "
                "(or SLIDESCORE_HOST / SLIDESCORE_KEY_FILE)")

    if os.path.exists(args.out):
        shutil.rmtree(args.out)
    os.makedirs(args.out)

    t_import = time.perf_counter()
    from valis import registration
    import_s = time.perf_counter() - t_import
    instrument()

    extra = json.loads(args.valis_kwargs)
    if args.non_rigid:
        from valis import non_rigid_registrars
        kind, *opts = args.non_rigid.split(":")
        if kind == "deepflow":
            nr = non_rigid_registrars.OpticalFlowWarper(flow_scale=float(opts[0]) if opts else 1.0)
        elif kind == "dis":
            nr = non_rigid_registrars.DISOpticalFlowWarper(preset=opts[0] if opts else "medium",
                                                           flow_scale=float(opts[1]) if len(opts) > 1 else 1.0)
        else:
            p.error(f"unknown --non-rigid {args.non_rigid}")
        extra["non_rigid_registrar_cls"] = nr
    prof = cProfile.Profile() if args.profile else None
    t0 = time.perf_counter()
    if prof:
        prof.enable()
    reg_kwargs = {}
    if args.slidescore_images:
        # Mirror registration/api.py register_slides()/_create_reader().
        import tempfile
        import slidescore
        from valis import slide_io, valtils
        key = open(os.path.expanduser(args.slidescore_key_file)).read().strip()
        host = args.slidescore_host.rstrip("/")
        reader_dict, img_list = {}, []
        for iid in [int(x) for x in args.slidescore_images.split(",")]:
            path = f"slidescore://{args.slidescore_study}/{iid}"
            reader_dict[valtils.get_name(path)] = slide_io.SlideScoreSlideReader(
                src_f=path, slidescore_client=slidescore.APIClient(host, key),
                study_id=args.slidescore_study, image_id=iid, use_tiles=True, slidescore_host=host)
            img_list.append(path)
        reg_kwargs["reader_dict"] = reader_dict
        reg = registration.Valis(tempfile.mkdtemp(prefix="valis_src_"), args.out, name="bench",
                                 img_list=img_list, **extra)
    else:
        reg = registration.Valis(args.src, args.out, name="bench", **extra)
    if args.reader:
        from valis import slide_io
        reg_kwargs["reader_cls"] = getattr(slide_io, args.reader)
    rigid, non_rigid, error_df = reg.register(**reg_kwargs)
    if prof:
        prof.disable()
    total = time.perf_counter() - t0

    try:
        registration.kill_jvm()
    except Exception:
        pass

    metrics = {}
    cols = [c for c in error_df.columns if c.endswith("_D") or c.endswith("rTRE")]
    for c in cols:
        s = error_df[c].dropna()
        if len(s):
            metrics[c] = float(s.median())

    result = {
        "label": args.label,
        "src": args.slidescore_images and f"slidescore study {args.slidescore_study} images {args.slidescore_images}" or args.src,
        "valis_kwargs": {k: (v if isinstance(v, (str, int, float, bool, list, dict, type(None))) else repr(v))
                         for k, v in extra.items()},
        "non_rigid": args.non_rigid,
        "reader": args.reader,
        "import_s": round(import_s, 2),
        "total_s": round(total, 2),
        "stages_s": {k: round(v, 2) for k, v in sorted(STAGE_TIMES.items(), key=lambda kv: -kv[1])},
        "metrics": metrics,
        "cpu_count": os.cpu_count(),
    }
    with open(os.path.join(args.out, "bench_result.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))

    if prof:
        s = io.StringIO()
        pstats.Stats(prof, stream=s).sort_stats("cumulative").print_stats(60)
        with open(os.path.join(args.out, "profile.txt"), "w") as f:
            f.write(s.getvalue())
        prof.dump_stats(os.path.join(args.out, "profile.prof"))
        print(s.getvalue()[:8000])


if __name__ == "__main__":
    sys.exit(main())
