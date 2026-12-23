"""Tests for SlideScoreSlideReader against the local mock tile server.

Run (no JVM needed):  PYTHONPATH=. python -m pytest --noconftest tests/test_slidescore_reader.py
"""
import glob
import os
import pickle
import sys

import cv2
import numpy as np
import pytest

pyvips = pytest.importorskip("pyvips")
pytest.importorskip("slidescore")

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "benchmarks"))
import slidescore_mock as sm  # noqa: E402
from bench_slidescore_reads import partial_windows  # noqa: E402
from valis import slide_io  # noqa: E402

W, H, TS = 1500, 1100, 256


@pytest.fixture(scope="module")
def mock_root(tmp_path_factory):
    d = tmp_path_factory.mktemp("ssmock")
    rng = np.random.default_rng(0)
    # Smooth-ish random image so JPEG content is non-trivial
    small = rng.integers(0, 255, size=(H // 25, W // 25, 3), dtype=np.uint8)
    img = cv2.resize(small, (W, H), interpolation=cv2.INTER_CUBIC)
    img[::50, :, :] = 255
    src = str(d / "synthetic.png")
    cv2.imwrite(src, img)
    sm.build_root([src], str(d / "root"))
    return str(d / "root")


def _server(root, **kw):
    srv = sm.serve_in_thread(root, **kw)
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def _reader(root, base, **kw):
    return list(sm.make_readers(root, base, kw).values())[0]


def reference_level(root, image_id, valis_level):
    """Independent reference: stitch the tile files from disk like the old code did."""
    info = sm.load_index(root)[image_id]
    max_level = info["max_level"]
    ss_level = max_level - valis_level
    lw, lh = info["width"] // 2 ** valis_level, info["height"] // 2 ** valis_level
    d = os.path.join(root, str(image_id), "i_files", str(ss_level))
    ncol = max(1, int(np.ceil(lw / TS)))
    nrow = max(1, int(np.ceil(lh / TS)))
    rows = [np.hstack([cv2.imread(os.path.join(d, f"{c}_{r}.jpeg")) for c in range(ncol)])
            for r in range(nrow)]
    full = np.vstack(rows)[:lh, :lw]
    return cv2.cvtColor(full, cv2.COLOR_BGR2RGB)


def reference_window(ref, xywh):
    x, y, w, h = xywh
    lh, lw = ref.shape[:2]
    w = max(0, min(w, lw - x))
    h = max(0, min(h, lh - y))
    if w <= 0 or h <= 0:
        return np.zeros((0, 0, 3), np.uint8)
    out = np.zeros((h, w, 3), np.uint8)
    x0, y0, x1, y1 = max(0, x), max(0, y), min(lw, x + w), min(lh, y + h)
    if x1 > x0 and y1 > y0:
        out[y0 - y:y1 - y, x0 - x:x1 - x] = ref[y0:y1, x0:x1]
    return out


def test_full_and_partial_reads_match_reference(mock_root):
    srv, base = _server(mock_root)
    try:
        r = _reader(mock_root, base)
        for lv in range(0, 4):
            ref = reference_level(mock_root, r.image_id, lv)
            got = r.slide2image(level=lv)
            assert got.shape == ref.shape
            assert np.array_equal(got, ref), lv
            for win in partial_windows(ref.shape[1], ref.shape[0], TS):
                p = r.slide2image(level=lv, xywh=win)
                assert np.array_equal(p, reference_window(ref, win)), (lv, win)
        v = r.slide2vips(level=1)
        assert (v.width, v.height) == (W // 2, H // 2)
    finally:
        srv.shutdown()


def test_cache_avoids_refetch_and_uses_concurrency(mock_root):
    srv, base = _server(mock_root, latency_ms=20)
    try:
        r = _reader(mock_root, base, max_workers=8)
        a = r.slide2image(level=0)
        n1 = srv.stats.tiles
        assert n1 == int(np.ceil(W / TS) * np.ceil(H / TS))
        assert srv.stats.max_inflight > 1
        assert srv.stats.connections <= 8
        b = r.slide2image(level=0)
        c = r.slide2image(level=0, xywh=(100, 100, 300, 300))
        assert srv.stats.tiles == n1
        assert np.array_equal(a, b)
        assert np.array_equal(c, a[100:400, 100:400])
        r.clear_tile_cache()
        r.slide2image(level=0, xywh=(0, 0, 10, 10))
        assert srv.stats.tiles == n1 + 1
    finally:
        srv.shutdown()


def test_cache_disabled(mock_root):
    srv, base = _server(mock_root)
    try:
        r = _reader(mock_root, base, tile_cache_mb=0)
        r.slide2image(level=2)
        n1 = srv.stats.tiles
        r.slide2image(level=2)
        assert srv.stats.tiles == 2 * n1
    finally:
        srv.shutdown()


def test_retries_recover_transient_5xx(mock_root):
    srv, base = _server(mock_root, fail_first=2)
    try:
        r = _reader(mock_root, base, retry_backoff_s=0.001, max_retries=3)
        got = r.slide2image(level=1)
        assert np.array_equal(got, reference_level(mock_root, r.image_id, 1))
        assert r.n_failed_tiles == 0
        assert srv.stats.injected_failures > 0
    finally:
        srv.shutdown()


def test_persistent_failure_gives_black_tiles_and_warning(mock_root):
    srv, base = _server(mock_root, fail_first=100)
    try:
        r = _reader(mock_root, base, retry_backoff_s=0.001, max_retries=1)
        with pytest.warns(UserWarning) as rec:
            got = r.slide2image(level=1)
        assert got.shape == (H // 2, W // 2, 3)
        assert not got.any()
        n_tiles = int(np.ceil(W / 2 / TS) * np.ceil(H / 2 / TS))
        assert r.n_failed_tiles == n_tiles
        assert srv.stats.tiles == 2 * n_tiles  # 1 try + 1 retry each
        assert any(f"{n_tiles} of {n_tiles} tiles" in str(w.message) for w in rec)
    finally:
        srv.shutdown()


def test_pickle_roundtrip(mock_root):
    srv, base = _server(mock_root)
    try:
        r = _reader(mock_root, base, max_workers=4)
        a = r.slide2image(level=2)
        r2 = pickle.loads(pickle.dumps(r))
        assert r2.max_workers == 4
        assert np.array_equal(r2.slide2image(level=2), a)
        r2.close()
    finally:
        srv.shutdown()


def test_legacy_fetch_and_stitch(mock_root):
    srv, base = _server(mock_root)
    try:
        r = _reader(mock_root, base)
        info = sm.load_index(mock_root)[r.image_id]
        tiles = r.fetch_tiles(info["max_level"], 0, 6, 0, 5)
        st = r.stitch_tiles(tiles)[:H, :W]
        assert np.array_equal(cv2.cvtColor(st, cv2.COLOR_BGR2RGB), reference_level(mock_root, r.image_id, 0))
    finally:
        srv.shutdown()


def test_levels_never_zero_px_and_keep_deepzoom_count(mock_root):
    srv, base = _server(mock_root)
    try:
        r = _reader(mock_root, base)
        dims = np.asarray(r.metadata.slide_dimensions)
        max_level = int(np.ceil(np.log2(max(W, H))))
        assert len(dims) == max_level + 1
        assert dims.min() >= 1
        assert tuple(dims[-1]) == (1, 1)
        for k, (w, h) in enumerate(dims):
            assert (w, h) == (max(1, W // 2 ** k), max(1, H // 2 ** k))
        assert r.slide2image(level=max_level).shape == (1, 1, 3)
        assert r.slide2image(level=max_level - 1).shape == (1, 1, 3)
    finally:
        srv.shutdown()


def test_rejected_auth_is_refreshed_once(mock_root):
    srv, base = _server(mock_root)
    try:
        r = _reader(mock_root, base, tile_cache_mb=0)
        r._get_image_metadata()
        r._img_auth = {"urlPart": "expired", "cookiePart": "expired"}
        client = r.slidescore_client
        n0 = client.n_api_calls
        img = r.slide2image(level=0)
        np.testing.assert_array_equal(img, reference_level(mock_root, r.image_id, 0))
        assert client.n_api_calls - n0 == 1
    finally:
        srv.shutdown()


def test_api_requests_time_out():
    import socket
    import time

    import requests

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    sock.listen(1)  # accepts the connection but never answers
    try:
        class Client:
            end_point = f"http://127.0.0.1:{sock.getsockname()[1]}/Api/"
            api_token = "token"

        r = slide_io.SlideScoreSlideReader.__new__(slide_io.SlideScoreSlideReader)
        r.slidescore_client = Client()
        r.max_workers, r.request_timeout, r.tile_cache_mb = 2, 0.5, 0
        r._init_runtime()
        t = time.perf_counter()
        with pytest.raises(requests.Timeout):
            r._api_get("GetTileServer", {"imageid": 1})
        assert time.perf_counter() - t < 5
    finally:
        sock.close()
