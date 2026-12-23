"""Local mock of the SlideScore DeepZoom tile server + a fake slidescore API client.

Lets SlideScoreSlideReader be tested/benchmarked without credentials or network.

Layout of a mock root directory::

    <root>/index.json                 {image_id: {"name", "src", "width", "height", "tile_size", ...}}
    <root>/<image_id>/i_files/<level>/<col>_<row>.jpeg   (DeepZoom, overlap 0)

Tiles are served at ``/i/{imageId}/{urlPart}/i_files/{level}/{col}_{row}.jpeg`` and
require the cookie ``t=<cookiePart>``, like the real tile server.

CLI::

    python benchmarks/slidescore_mock.py build --out ROOT SLIDE [SLIDE ...] [--max-dim 16384]
    python benchmarks/slidescore_mock.py serve --root ROOT [--port 0] [--latency-ms 30]

To keep large WSIs cheap, ``build`` only writes DeepZoom levels whose larger side is
<= ``--max-dim``; the level numbering is identical to a full pyramid of the original
slide (levels above that return 404). VALIS never reads those levels during
registration.

``serve`` prints ``PORT <n>`` on its first stdout line. Extra endpoints:
``GET /__stats`` (JSON counters) and ``GET /__reset``. ``--fail-rate p`` makes a tile
request return 503 with probability p; ``--fail-first n`` fails the first n requests
of every tile (to exercise retries).
"""
import argparse
import json
import math
import os
import random
import shutil
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

URL_PART = "mockurlpart"
COOKIE_PART = "mockcookie"
TILE_SIZE = 256


# ----------------------------------------------------------------------------
# Building DeepZoom trees
# ----------------------------------------------------------------------------
def _dz_max_level(w, h):
    return int(math.ceil(math.log2(max(w, h))))


def build_dz(src_f, out_dir, image_id, tile_size=TILE_SIZE, max_dim=16384, quality=85):
    """Write a DeepZoom tile tree for ``src_f`` to ``out_dir/<image_id>/i_files``."""
    import pyvips

    full = pyvips.Image.new_from_file(src_f)
    W, H = full.width, full.height
    max_level = _dz_max_level(W, H)
    # Shrink so the largest stored level is <= max_dim. Level numbering is kept:
    # a DZ of the image shrunk by 2**s has max level (max_level - s) and its level k
    # has the same downsample (2**(max_level-k)) w.r.t. the original as level k of
    # the full pyramid.
    s = 0
    while max(W, H) / 2 ** s > max_dim:
        s += 1
    if s:
        tw = int(math.ceil(W / 2 ** s))
        th = int(math.ceil(H / 2 ** s))
        img = pyvips.Image.thumbnail(src_f, tw, height=th, size="force")
    else:
        img = full
    if img.hasalpha():
        img = img.flatten(background=[255, 255, 255])
    if img.bands == 1:
        img = img.bandjoin([img, img])
    img = img.extract_band(0, n=3).cast("uchar")
    assert _dz_max_level(img.width, img.height) == max_level - s, (W, H, img.width, img.height, s)

    dst = os.path.join(out_dir, str(image_id))
    if os.path.exists(dst):
        shutil.rmtree(dst)
    os.makedirs(dst)
    base = os.path.join(dst, "i")
    img.dzsave(base, tile_size=tile_size, overlap=0, suffix=f".jpeg[Q={quality}]",
               depth="onepixel", layout="dz")
    return {"name": os.path.basename(src_f), "src": os.path.abspath(src_f), "width": W,
            "height": H, "tile_size": tile_size, "stored_max_level": max_level - s,
            "max_level": max_level}


def build_root(slides, out_dir, max_dim=16384, first_id=1001):
    os.makedirs(out_dir, exist_ok=True)
    index = {}
    for i, f in enumerate(slides):
        image_id = first_id + i
        t0 = time.time()
        index[str(image_id)] = build_dz(f, out_dir, image_id, max_dim=max_dim)
        print(f"built {image_id} <- {f} in {time.time() - t0:.1f}s", flush=True)
    with open(os.path.join(out_dir, "index.json"), "w") as fh:
        json.dump(index, fh, indent=2)
    return index


def load_index(root):
    with open(os.path.join(root, "index.json")) as fh:
        return {int(k): v for k, v in json.load(fh).items()}


# ----------------------------------------------------------------------------
# Tile server
# ----------------------------------------------------------------------------
class _Stats(object):
    def __init__(self):
        self.lock = threading.Lock()
        self.reset()

    def reset(self):
        self.tiles = 0
        self.tile_bytes = 0
        self.not_found = 0
        self.injected_failures = 0
        self.auth_failures = 0
        self.connections = 0
        self.max_inflight = 0
        self.inflight = 0
        self.per_tile = {}

    def as_dict(self):
        return {"tiles": self.tiles, "tile_bytes": self.tile_bytes, "not_found": self.not_found,
                "injected_failures": self.injected_failures, "auth_failures": self.auth_failures,
                "connections": self.connections, "max_inflight": self.max_inflight,
                "unique_tiles": len(self.per_tile)}


def make_server(root, port=0, latency_ms=0.0, fail_rate=0.0, fail_first=0, host="127.0.0.1"):
    stats = _Stats()
    rng = random.Random(0)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"  # keep-alive, like a real server

        def setup(self):
            super().setup()
            with stats.lock:
                stats.connections += 1

        def log_message(self, *a):
            pass

        def _send(self, code, body=b"", ctype="application/octet-stream"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if body:
                self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/__stats":
                with stats.lock:
                    return self._send(200, json.dumps(stats.as_dict()).encode(), "application/json")
            if path == "/__reset":
                with stats.lock:
                    stats.reset()
                return self._send(200, b"{}", "application/json")
            parts = path.strip("/").split("/")
            # i/{id}/{urlPart}/i_files/{level}/{col}_{row}.jpeg
            if len(parts) != 6 or parts[0] != "i" or parts[3] != "i_files":
                return self._send(404)
            with stats.lock:
                stats.inflight += 1
                stats.max_inflight = max(stats.max_inflight, stats.inflight)
            try:
                if latency_ms:
                    time.sleep(latency_ms / 1000.0)
                cookie = self.headers.get("Cookie", "")
                if parts[2] != URL_PART or f"t={COOKIE_PART}" not in cookie:
                    with stats.lock:
                        stats.auth_failures += 1
                    return self._send(403)
                key = (parts[1], parts[4], parts[5])
                with stats.lock:
                    stats.tiles += 1
                    n_seen = stats.per_tile.get(key, 0)
                    stats.per_tile[key] = n_seen + 1
                    fail = n_seen < fail_first or (fail_rate > 0 and rng.random() < fail_rate)
                    if fail:
                        stats.injected_failures += 1
                if fail:
                    return self._send(503)
                f = os.path.join(root, parts[1], "i_files", parts[4], parts[5])
                try:
                    with open(f, "rb") as fh:
                        body = fh.read()
                except OSError:
                    with stats.lock:
                        stats.not_found += 1
                    return self._send(404)
                with stats.lock:
                    stats.tile_bytes += len(body)
                return self._send(200, body, "image/jpeg")
            finally:
                with stats.lock:
                    stats.inflight -= 1

    class Server(ThreadingHTTPServer):
        daemon_threads = True
        request_queue_size = 256

    srv = Server((host, port), Handler)
    srv.stats = stats
    return srv


def serve_in_thread(root, **kw):
    """Start the mock in a daemon thread (for tests). Returns the server; call .shutdown()."""
    srv = make_server(root, **kw)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv


class MockServerProcess(object):
    """Run the mock tile server in a subprocess (keeps its GIL out of timings)."""

    def __init__(self, root, latency_ms=0.0, fail_rate=0.0, fail_first=0):
        cmd = [sys.executable, os.path.abspath(__file__), "serve", "--root", root,
               "--latency-ms", str(latency_ms), "--fail-rate", str(fail_rate),
               "--fail-first", str(fail_first)]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True)
        line = self.proc.stdout.readline().strip()
        assert line.startswith("PORT "), line
        self.port = int(line.split()[1])
        self.base = f"http://127.0.0.1:{self.port}"

    def _get(self, path):
        import urllib.request
        with urllib.request.urlopen(self.base + path) as r:
            return json.loads(r.read())

    def stats(self):
        return self._get("/__stats")

    def reset(self):
        self._get("/__reset")

    def stop(self):
        self.proc.terminate()
        self.proc.wait(10)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.stop()


# ----------------------------------------------------------------------------
# Fake slidescore.APIClient
# ----------------------------------------------------------------------------
class _FakeResponse(object):
    def __init__(self, payload):
        self._payload = payload
        self.status_code = 200

    def json(self):
        return self._payload


class FakeSlideScoreClient(object):
    """Answers the two API calls SlideScoreSlideReader makes. Picklable."""

    def __init__(self, base_url, index):
        self.end_point = base_url.rstrip("/") + "/Api/"
        self.index = {int(k): v for k, v in index.items()}
        self.n_api_calls = 0

    def perform_request(self, request, data, method="POST"):
        self.n_api_calls += 1
        image_id = int(data.get("imageid", data.get("imageId")))
        info = self.index[image_id]
        if request == "GetImageMetadata":
            ml = int(math.ceil(math.log2(max(info["width"], info["height"]))))
            return _FakeResponse({"success": True, "metadata": {
                "level0Width": info["width"], "level0Height": info["height"],
                "osdTileSize": info["tile_size"], "level0TileWidth": info["tile_size"],
                "level0TileHeight": info["tile_size"], "mppX": 0.25, "mppY": 0.25,
                "objectivePower": 40, "backgroundColor": "#FFFFFF", "levelCount": ml + 1,
                "downsamples": [2 ** i for i in range(ml + 1)]}})
        if request == "GetTileServer":
            return _FakeResponse({"urlPart": URL_PART, "cookiePart": COOKIE_PART,
                                  "expiresOn": "2099-01-01T00:00:00Z"})
        raise ValueError(f"FakeSlideScoreClient: unsupported request {request}")


def make_readers(root, base_url, reader_kwargs=None, study_id=1):
    """{original slide path: SlideScoreSlideReader} for every image in the mock root."""
    from valis import slide_io

    index = load_index(root)
    client = FakeSlideScoreClient(base_url, index)
    readers = {}
    for image_id, info in index.items():
        readers[info["src"]] = slide_io.SlideScoreSlideReader(
            src_f=info["src"], slidescore_client=client, study_id=study_id, image_id=image_id,
            use_tiles=True, slidescore_host=base_url, **(reader_kwargs or {}))
    return readers


def main(argv=None):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", required=True)
    b.add_argument("--max-dim", type=int, default=16384)
    b.add_argument("slides", nargs="+")
    s = sub.add_parser("serve")
    s.add_argument("--root", required=True)
    s.add_argument("--port", type=int, default=0)
    s.add_argument("--latency-ms", type=float, default=0.0)
    s.add_argument("--fail-rate", type=float, default=0.0)
    s.add_argument("--fail-first", type=int, default=0)
    a = p.parse_args(argv)
    if a.cmd == "build":
        build_root(a.slides, a.out, max_dim=a.max_dim)
    else:
        srv = make_server(a.root, port=a.port, latency_ms=a.latency_ms, fail_rate=a.fail_rate,
                          fail_first=a.fail_first)
        print(f"PORT {srv.server_address[1]}", flush=True)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
