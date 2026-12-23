"""Unit tests for valis.tissue_components on synthetic "processed" images (tissue bright)."""
import cv2
import numpy as np

from valis import tissue_components as tc


def _texture(h, w, seed):
    rng = np.random.default_rng(seed)
    t = cv2.GaussianBlur(rng.random((h, w)).astype(np.float32), (0, 0), 2.0)
    t = cv2.normalize(t, None, 90, 250, cv2.NORM_MINMAX)
    return t.astype(np.uint8)


def _blob(h, w, seed):
    rng = np.random.default_rng(seed)
    m = np.zeros((h, w), np.uint8)
    cv2.ellipse(m, (w // 2, h // 2), (int(w * 0.45), int(h * 0.4)), rng.uniform(0, 30), 0, 360, 1, -1)
    return m


def _slide(shape, pieces):
    """pieces: list of (texture, mask, x, y, angle)."""
    img = np.full(shape, 8, np.uint8)
    for tex, m, x, y, ang in pieces:
        h, w = tex.shape
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
        t = cv2.warpAffine(tex, M, (w, h))
        mm = cv2.warpAffine(m, M, (w, h), flags=cv2.INTER_NEAREST)
        roi = img[y:y + h, x:x + w]
        roi[mm > 0] = t[mm > 0]
    return img


def _main(seed=0):
    # two fragments of one section, 60 px apart (a "biopsy in pieces")
    return [(_texture(260, 300, seed), _blob(260, 300, seed + 1)),
            (_texture(220, 200, seed + 2), _blob(220, 200, seed + 3))]


def _stack(n, control_on=(), control_seed=99):
    (t1, m1), (t2, m2) = _main()
    slides = {}
    for i in range(n):
        dx, dy, ang = 40 + 15 * i, 60 + 10 * i, 3 * i
        pcs = [(t1, m1, dx, dy, ang), (t2, m2, dx + 360, dy + 30, ang)]
        if i in control_on:
            pcs.append((_texture(200, 200, control_seed + i), _blob(200, 200, control_seed), 700, 500 + 20 * i, 0))
        slides[f"s{i}"] = (_slide((800, 1000), pcs), None)
    return slides


def test_clean_stack_is_noop():
    info = tc.find_shared_components(_stack(3))
    for d in info.values():
        assert d["keep"] == set(range(1, d["n"] + 1))


def test_control_dropped_fragments_kept():
    info = tc.find_shared_components(_stack(3, control_on=(1,)))
    d = info["s1"]
    assert d["n"] == 3
    dropped = set(range(1, d["n"] + 1)) - d["keep"]
    assert len(dropped) == 1
    (c,) = dropped
    ys, xs = np.where(d["labels"] == c)
    assert xs.mean() > 650  # the control piece on the right
    for nm in ("s0", "s2"):
        assert info[nm]["keep"] == set(range(1, info[nm]["n"] + 1))


def test_keep_region_and_apply():
    info = tc.find_shared_components(_stack(3, control_on=(1,)))
    region = tc._keep_region(info["s1"])
    assert region[600, 800] == 0 and region[150, 150] > 0
    big = np.full((1600, 2000), 255, np.uint8)
    out = tc.apply_keep_region(big, (None, region))
    assert out.shape == big.shape and out[1200, 1600] == 0 and out[300, 300] == 255
