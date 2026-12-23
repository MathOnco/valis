"""Tests for the OD tissue mask used by preprocessing.OD."""
import numpy as np
import cv2

from valis import preprocessing


def _whole_glass_slide():
    """Glass with a coverslip frame, a dark label band and one faint tissue piece."""
    rng = np.random.default_rng(0)
    img = np.full((500, 1000, 3), 236, np.float32) + rng.normal(0, 1.5, (500, 1000, 3))
    cv2.rectangle(img, (40, 20), (960, 470), (190, 190, 190), 3)          # coverslip edge
    img[480:, :] = 40                                                    # holder / label
    cv2.line(img, (60, 455), (940, 455), (205, 205, 205), 2)             # scratch
    tissue = np.zeros((500, 1000), np.uint8)
    cv2.ellipse(tissue, (600, 250), (150, 120), 0, 0, 360, 255, -1)
    img[tissue > 0] = (222, 220, 224)                                    # faint counterstain
    cv2.circle(img, (600, 250), 50, (150, 110, 80), -1)                  # dense DAB core
    return np.clip(img, 0, 255).astype(np.uint8), tissue > 0


def test_od_mask_finds_faint_tissue_and_ignores_glass_artefacts():
    img, truth = _whole_glass_slide()
    mask = preprocessing.od_tissue_mask(img) > 0
    ys, xs = np.nonzero(mask)
    t_ys, t_xs = np.nonzero(truth)
    # covers the faint tissue, not only the dense core
    assert (mask & truth).sum() > 0.9 * truth.sum()
    # bounding box hugs the tissue: no coverslip frame, scratch or label band
    assert abs(xs.min() - t_xs.min()) < 15 and abs(xs.max() - t_xs.max()) < 15
    assert abs(ys.min() - t_ys.min()) < 15 and abs(ys.max() - t_ys.max()) < 15


def test_od_mask_is_deterministic_and_empty_on_blank_glass():
    img, _ = _whole_glass_slide()
    assert np.array_equal(preprocessing.od_tissue_mask(img), preprocessing.od_tissue_mask(img))
    blank = np.full((300, 400, 3), 235, np.uint8)
    assert preprocessing.od_tissue_mask(blank).sum() == 0


def test_brightfield_mask_falls_back_to_entropy(monkeypatch):
    img, _ = _whole_glass_slide()
    sentinel = np.full(img.shape[:2], 255, np.uint8)
    monkeypatch.setattr(preprocessing, "od_tissue_mask", lambda im: np.zeros(im.shape[:2], np.uint8))
    monkeypatch.setattr(preprocessing, "entropy_mask", lambda im: sentinel)
    assert preprocessing.tissue_mask_for_brightfield(img, "od") is sentinel
    monkeypatch.setenv("VALIS_TISSUE_MASK", "entropy")
    assert preprocessing.tissue_mask_for_brightfield(img) is sentinel


def _slide_with_pieces(pieces):
    """Plain glass with stained ellipses given as (cx, cy, ax, ay)."""
    rng = np.random.default_rng(1)
    img = np.full((500, 1000, 3), 236, np.float32) + rng.normal(0, 1.5, (500, 1000, 3))
    for cx, cy, ax, ay in pieces:
        cv2.ellipse(img, (cx, cy), (ax, ay), 0, 0, 360, (170, 140, 160), -1)
    return np.clip(img, 0, 255).astype(np.uint8)


def test_od_mask_drops_isolated_control_tissue():
    # main section on the right, small control far to the left (like on-slide IHC controls)
    img = _slide_with_pieces([(700, 250, 160, 130), (130, 130, 70, 55)])
    mask = preprocessing.od_tissue_mask(img) > 0
    assert mask[250, 700] and not mask[130, 130]
    # grouping off keeps it, as before
    assert (preprocessing.od_tissue_mask(img, group_gap=0) > 0)[130, 130]


def test_od_mask_keeps_nearby_fragments_and_similar_sized_sections():
    # fragment close to the main tissue is part of it
    img = _slide_with_pieces([(600, 250, 150, 120), (820, 250, 55, 45)])
    assert (preprocessing.od_tissue_mask(img) > 0)[250, 820]
    # two serial sections of similar size far apart are both kept
    img = _slide_with_pieces([(220, 250, 130, 110), (780, 250, 125, 105)])
    mask = preprocessing.od_tissue_mask(img) > 0
    assert mask[250, 220] and mask[250, 780]
