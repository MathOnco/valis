"""Run only the tissue-component filter on a slide directory (no registration).

    PYTHONPATH=. python benchmarks/probe_tissue_components.py SRC_DIR OUT_DIR [params-json]
SRC_DIR may be "slidescore:<study>:<id>,<id>,..." (key read from ~/valis-perf/pai_key, as in the shared bench).
Prints per-slide kept/dropped components and timing; writes *_components.png to OUT_DIR/<name>/masks.
"""
import json
import sys
import time

import pyvips

# production has no OpenSlide; make libvips use its TIFF loader for .tif/.svs
pyvips.operation_block_set("VipsForeignLoadOpenslide", True)

from valis import registration, tissue_components  # noqa: E402


def main():
    src, out = sys.argv[1], sys.argv[2]
    params = json.loads(sys.argv[3]) if len(sys.argv) > 3 else None
    reader_dict = None
    if src.startswith("slidescore:"):
        import os
        import tempfile
        import slidescore
        from valis import slide_io, valtils
        _, study, ids = src.split(":")
        key = open(os.path.expanduser("~/valis-perf/pai_key")).read().strip()
        host = "https://pai.slidescore.com"
        reader_dict, img_list = {}, []
        for iid in [int(x) for x in ids.split(",")]:
            path = f"slidescore://{study}/{iid}"
            reader_dict[valtils.get_name(path)] = slide_io.SlideScoreSlideReader(
                src_f=path, slidescore_client=slidescore.APIClient(host, key),
                study_id=int(study), image_id=iid, use_tiles=True, slidescore_host=host)
            img_list.append(path)
        reg = registration.Valis(tempfile.mkdtemp(prefix="valis_src_"), out, name="probe", img_list=img_list)
    else:
        reg = registration.Valis(src, out, name="probe")
    reg.convert_imgs(series=reg.series, reader_dict=reader_dict)
    procs = reg.create_img_processor_dict(brightfield_processing_cls=registration.DEFAULT_BRIGHTFIELD_CLASS,
                                          brightfield_processing_kwargs=registration.DEFAULT_BRIGHTFIELD_PROCESSING_ARGS,
                                          if_processing_cls=registration.DEFAULT_FLOURESCENCE_CLASS,
                                          if_processing_kwargs=registration.DEFAULT_FLOURESCENCE_PROCESSING_ARGS)
    t0 = time.perf_counter()
    res = tissue_components.find_shared_tissue_masks(reg, procs, params)
    dt = time.perf_counter() - t0
    summ = {k: {kk: vv for kk, vv in v.items() if kk != "links"} for k, v in getattr(reg, "tissue_components_summary", {}).items()}
    print(json.dumps({"time_s": round(dt, 2), "changed": sorted(k for k, v in res.items() if v[1] is not None),
                      "summary": summ}))
    try:
        registration.kill_jvm()
    except Exception:
        pass


if __name__ == "__main__":
    main()
