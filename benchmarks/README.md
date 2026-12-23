# Benchmarks

Run from the repository root with the checkout on `PYTHONPATH`.

| Script | What it does |
|---|---|
| `bench_register.py` | Full `Valis.register()` on a folder of slides or on SlideScore images; writes per-stage wall times and the registration error columns to `<out>/bench_result.json`. `--profile` adds a cProfile dump. |
| `bench_slidescore_reads.py` | Speed and pixel-equality check of `SlideScoreSlideReader` against the local mock server (or a real server with `--slidescore-images`). |
| `bench_slidescore_register.py` | `Valis.register()` with every slide read through `SlideScoreSlideReader`, against the mock or a real server. |
| `slidescore_mock.py` | Local mock of the SlideScore DeepZoom tile server and API client; also used by `tests/test_slidescore_reader.py`. |
| `ss_real.py` | Helpers for read-only benchmarking against a real SlideScore server. |

Real-server runs need the server URL and a file containing an API key, given as
`--slidescore-host` / `--slidescore-key-file` or as `SLIDESCORE_HOST` /
`SLIDESCORE_KEY_FILE`.

Examples:

```bash
# local example data
PYTHONPATH=. python benchmarks/bench_register.py --src examples/example_datasets/ihc --out /tmp/bench_ihc

# SlideScore images, read the same way production does
SLIDESCORE_HOST=https://<server> SLIDESCORE_KEY_FILE=~/key.txt \
PYTHONPATH=. python benchmarks/bench_register.py --slidescore-images 103,104 --slidescore-study 3 --out /tmp/bench_ss
```

Environment variables read by valis that are useful when benchmarking:

- `VALIS_TISSUE_MASK`: `od` (default) or `entropy` (the previous brightfield tissue mask).
- `VALIS_RIGID_N_WORKERS`: number of threads for rigid feature detection/matching (1 = serial).
- `VALIS_SLIDESCORE_MAX_INFLIGHT`: process-wide cap on concurrent SlideScore tile requests (default 32).
- `VALIS_INVERSE_FIELD_THREADS`: threads used to invert displacement fields.
