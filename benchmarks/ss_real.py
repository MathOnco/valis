"""Helpers for benchmarking SlideScoreSlideReader against a real SlideScore server.

Read-only: only GetImageMetadata, GetTileServer and /i/ tile requests are made (by
the reader). The API key is read from a file and never printed.
"""
import os
import threading

import requests

COUNTS = {"tile_requests": 0, "other_requests": 0, "new_connections": 0}
_lock = threading.Lock()
_installed = False


def install_counters():
    """Count HTTP requests (requests.get also goes through Session.request) and new connections."""
    global _installed
    if _installed:
        return COUNTS
    orig_request = requests.Session.request

    def request(self, method, url, *a, **kw):
        with _lock:
            if "/i_files/" in str(url):
                COUNTS["tile_requests"] += 1
            else:
                COUNTS["other_requests"] += 1
        return orig_request(self, method, url, *a, **kw)

    requests.Session.request = request

    import urllib3.connection as uc
    for cls in (uc.HTTPConnection, uc.HTTPSConnection):
        orig_connect = cls.connect

        def connect(self, _orig=orig_connect):
            with _lock:
                COUNTS["new_connections"] += 1
            return _orig(self)

        cls.connect = connect
    _installed = True
    return COUNTS


def reset_counters():
    with _lock:
        for k in COUNTS:
            COUNTS[k] = 0


def snapshot():
    with _lock:
        return dict(COUNTS)


def make_real_readers(image_ids, study_id, host=None, key_file=None, reader_kwargs=None):
    """{slidescore://study/id: reader}, built exactly like registration/api.py does.

    `host` and `key_file` default to $SLIDESCORE_HOST and $SLIDESCORE_KEY_FILE.
    """
    host = host or os.environ["SLIDESCORE_HOST"]
    key_file = key_file or os.environ["SLIDESCORE_KEY_FILE"]
    import slidescore
    from valis import slide_io

    key = open(os.path.expanduser(key_file)).read().strip()
    host = host.rstrip("/")
    readers = {}
    for iid in image_ids:
        path = f"slidescore://{study_id}/{iid}"
        readers[path] = slide_io.SlideScoreSlideReader(
            src_f=path, slidescore_client=slidescore.APIClient(host, key), study_id=study_id,
            image_id=iid, use_tiles=True, slidescore_host=host, **(reader_kwargs or {}))
    return readers
