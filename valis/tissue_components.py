"""Detect and drop tissue pieces that have no counterpart in the other slides.

Typical case: IHC slides carry an on-slide control tissue (tonsil, appendix,
cell-line pellets, ...) that is absent from the H&E and often from the other
IHCs. If the control stays in the tissue mask, it is included in the rigid
crop, attracts feature matches, biases the rigid transform and inflates the
non-rigid mask/bbox.

Approach (runs on the low-res ``Slide.image`` before rigid processing):

1. For each slide, make a tissue mask from the processed (stain-agnostic)
   thumbnail, limited to the area of the processor's own mask, and split it
   into connected components after a dilation that merges nearby fragments.
2. If no slide has more than one component, stop (no-op, ~zero cost).
3. Detect SIFT features in each slide and match every pair of slides.
   Sequential RANSAC (similarity model) finds up to ``max_models`` geometric
   models per pair, so pieces that move differently (e.g. controls placed
   elsewhere on each slide) are separated from the main tissue.
4. Components linked by inlier matches are merged with union-find into
   clusters ("the same physical tissue across slides"). Clusters spanning the
   largest number of slides are kept. A component outside those clusters is
   still kept if, mapped with the pair transforms of the kept tissue, it lands
   on tissue in every other slide (feature-poor but genuine fragments).
5. The remaining components are removed from the processor mask, which is
   then used for the rigid crop, rigid feature filtering, the overlap crop and
   the non-rigid mask.

Legitimate multi-piece sections (biopsy fragments cut from one block) keep
their relative geometry across serial sections, so every fragment matches its
counterparts under the same model and is kept.
"""
import os

import cv2
import numpy as np

from . import warp_tools
from . import valtils

DEFAULT_PARAMS = {
    "merge_frac": 0.015,      # dilation diameter (fraction of max image dim) used to merge fragments
    "min_comp_frac": 0.02,    # components smaller than this fraction of a slide's tissue are ignored (left as is)
    "n_features": 4000,
    "ratio": 0.8,             # Lowe ratio test
    "ransac_frac": 0.02,      # RANSAC threshold as a fraction of the max image dim
    "min_inliers": 10,        # minimum inliers for a RANSAC model
    "min_edge": 5,            # minimum inlier matches linking two components
    "max_models": 3,
    "land_frac": 0.5,         # min fraction of a warped component that must land on tissue
    "detector": "sift",       # "sift" or "vgg" (BRISK+VGG, as VALIS' sorting matcher; ~3x slower, not better here)
    "tie_area_ratio": 0.67,   # among clusters spanning equally many slides, drop those whose mean area share
                              # is below this fraction of the largest one
}


def _fine_tissue_mask(processed, region_mask):
    """Otsu threshold of the processed image (tissue is bright), limited to the processor's mask."""
    p = processed if processed.dtype == np.uint8 else cv2.normalize(processed, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    blur = cv2.GaussianBlur(p, (5, 5), 0)
    vals = blur[region_mask > 0] if region_mask is not None and region_mask.any() else blur.ravel()
    t, _ = cv2.threshold(vals.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    try:
        # lower of the 3-class thresholds: keeps faint tissue next to very dark (e.g. DAB) tissue
        from skimage.filters import threshold_multiotsu
        t = min(t, threshold_multiotsu(vals, classes=3)[0])
    except Exception:
        pass
    # ... and never above "clearly brighter than background" (robust background level + margin)
    bgv = vals[vals <= t]
    if bgv.size:
        med = np.median(bgv)
        mad = np.median(np.abs(bgv - med)) + 1
        t = min(t, med + max(15, 6 * mad))
    m = (blur > t).astype(np.uint8)
    if region_mask is not None:
        m[region_mask == 0] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return _remove_border_strips(m)


def _remove_border_strips(m, max_thickness_frac=0.01):
    """Drop thin objects touching the image border (slide/coverslip edges, scanner margins)."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    H, W = m.shape
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        on_border = x == 0 or y == 0 or x + w >= W or y + h >= H
        if on_border and area / max(w, h) < max_thickness_frac * max(H, W):
            m[lab == i] = 0
    return m


def _components(mask, merge_frac, min_comp_frac):
    """Label components after dilation. Returns label image (0=bg/ignored) and number of labels."""
    k = max(3, int(round(max(mask.shape) * merge_frac)) | 1)
    dil = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lab = cv2.connectedComponents(dil)
    total = float(mask.sum()) + 1
    out = np.zeros(mask.shape, np.int32)
    j = 0
    for i in range(1, n):
        comp = lab == i
        if (mask[comp] > 0).sum() / total >= min_comp_frac:
            j += 1
            out[comp] = j
    return out, j


def _sift(img, mask, n_features):
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    eq = clahe.apply(img)
    sift = cv2.SIFT_create(nfeatures=n_features)
    kp, desc = sift.detectAndCompute(eq, mask)
    if desc is None or len(kp) == 0:
        return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)
    return np.array([k.pt for k in kp], np.float32), desc


def _vgg(img, mask, n_features):
    from . import feature_detectors
    eq = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)
    fd = feature_detectors.VggFD()
    xy, desc = fd.detect_and_compute(eq, mask)
    if desc is None or len(xy) == 0:
        return np.zeros((0, 2), np.float32), np.zeros((0, 64), np.float32)
    return np.asarray(xy, np.float32), np.asarray(desc, np.float32)


def _match(d1, d2, ratio):
    if len(d1) < 3 or len(d2) < 3:
        return np.zeros((0, 2), int)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    knn = bf.knnMatch(d1, d2, k=2)
    good = [(m.queryIdx, m.trainIdx) for m, *rest in knn if len(rest) and m.distance < ratio * rest[0].distance]
    return np.array(good, int).reshape(-1, 2)


def _sequential_ransac(xy1, xy2, thr, min_inliers, max_models):
    """Yield (M 2x3, inlier index array) for up to max_models similarity models."""
    remaining = np.arange(len(xy1))
    models = []
    for _ in range(max_models):
        if len(remaining) < min_inliers:
            break
        M, inl = cv2.estimateAffinePartial2D(xy1[remaining], xy2[remaining], method=cv2.RANSAC,
                                             ransacReprojThreshold=thr, maxIters=5000, confidence=0.995)
        if M is None:
            break
        inl = inl.ravel().astype(bool)
        if inl.sum() < min_inliers:
            break
        s = np.sqrt(abs(np.linalg.det(M[:, :2])))
        if 1 / 3 < s < 3:
            models.append((M, remaining[inl]))
        remaining = remaining[~inl]
    return models


class _UF:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def find_shared_components(slides, params=None):
    """Core decision on in-memory images.

    Parameters
    ----------
    slides : dict
        name -> (processed uint8 image, region mask (uint8, same shape) or None)

    Returns
    -------
    info : dict
        name -> {"labels": label image, "n": n components, "keep": set of kept labels}
        Empty dict if nothing needs to change.
    """
    prm = dict(DEFAULT_PARAMS)
    prm.update(params or {})
    names = list(slides.keys())
    info = {}
    for nm in names:
        img, region = slides[nm]
        m = _fine_tissue_mask(img, None)
        lab, n = _components(m, prm["merge_frac"], prm["min_comp_frac"])
        info[nm] = {"labels": lab, "n": n, "tissue": m, "keep": set(range(1, n + 1))}

    if len(names) < 2 or all(v["n"] <= 1 for v in info.values()):
        return {}

    feats = {}
    for nm in names:
        lab = info[nm]["labels"]
        fmask = (lab > 0).astype(np.uint8) * 255
        detect = _vgg if prm["detector"] == "vgg" else _sift
        xy, desc = detect(slides[nm][0], fmask, prm["n_features"])
        r = np.clip(np.round(xy[:, 1]).astype(int), 0, lab.shape[0] - 1)
        c = np.clip(np.round(xy[:, 0]).astype(int), 0, lab.shape[1] - 1)
        feats[nm] = (xy, desc, lab[r, c])

    uf = _UF()
    pair_models = {}  # (a, b) -> list of (M, set of (comp_a, comp_b) linked)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            xa, da, la = feats[a]
            xb, db, lb = feats[b]
            mt = _match(da, db, prm["ratio"])
            if len(mt) < prm["min_inliers"]:
                continue
            thr = prm["ransac_frac"] * max(info[b]["labels"].shape)
            models = _sequential_ransac(xa[mt[:, 0]], xb[mt[:, 1]], thr, prm["min_inliers"], prm["max_models"])
            pm = []
            for M, inl in models:
                ca, cb = la[mt[inl, 0]], lb[mt[inl, 1]]
                ok = (ca > 0) & (cb > 0)
                pairs, counts = np.unique(np.stack([ca[ok], cb[ok]], 1), axis=0, return_counts=True) if ok.any() else (np.zeros((0, 2), int), [])
                links = set()
                for (p, q), cnt in zip(pairs, counts):
                    if cnt >= prm["min_edge"]:
                        uf.union((a, int(p)), (b, int(q)))
                        links.add((int(p), int(q)))
                pm.append((M, links))
            pair_models[(a, b)] = pm

    nodes = [(nm, c) for nm in names for c in range(1, info[nm]["n"] + 1)]

    # Merge clusters that move together (same RANSAC model) in most slide pairs where both are seen,
    # e.g. fragments of one biopsy. A control that only coincidentally shares a model is not merged.
    together, apart = {}, {}
    for (a, b), pm in pair_models.items():
        roots_per_model = [{uf.find((a, p)) for p, _ in links} for _, links in pm]
        seen = sorted(set().union(*roots_per_model)) if roots_per_model else []
        for i_x, x in enumerate(seen):
            for y in seen[i_x + 1:]:
                key = (x, y)
                if any(x in r and y in r for r in roots_per_model):
                    together[key] = together.get(key, 0) + 1
                else:
                    apart[key] = apart.get(key, 0) + 1
    for (x, y), n_t in together.items():
        if n_t > apart.get((x, y), 0):
            uf.union(x, y)

    clusters = {}
    for nd in nodes:
        clusters.setdefault(uf.find(nd), set()).add(nd)
    span = {r: len({nm for nm, _ in mem}) for r, mem in clusters.items()}
    max_span = max(span.values())
    if max_span < 2:
        return {}
    top = [r for r in clusters if span[r] == max_span]
    if len(top) > 1:
        # Several independently moving bodies seen on equally many slides (e.g. similar controls on all
        # IHCs, main tissue not matched on one slide). Prefer the one covering more of each slide's tissue.
        tot = {nm: float((info[nm]["labels"] > 0).sum()) + 1 for nm in names}
        def share(r):
            return np.mean([float((info[nm]["labels"] == c).sum()) / tot[nm] for nm, c in clusters[r]])
        best = max(share(r) for r in top)
        top = [r for r in top if share(r) >= prm["tie_area_ratio"] * best]
    kept_nodes = set().union(*[clusters[r] for r in top])
    for nm in names:
        info[nm]["comp_span"] = {c: span[uf.find((nm, c))] for c in range(1, info[nm]["n"] + 1)}
        info[nm]["pair_links"] = {f"{a}-{b}": [sorted(l) for _, l in pm] for (a, b), pm in pair_models.items() if nm == a}

    # Second chance for components outside the kept clusters: do they land on tissue in all other slides?
    def main_transform(a, b):
        """Model (a->b) whose links connect kept components; None if unknown."""
        if (a, b) in pair_models:
            cands, inv = pair_models[(a, b)], False
        elif (b, a) in pair_models:
            cands, inv = pair_models[(b, a)], True
        else:
            return None
        best, best_n = None, 0
        for M, links in cands:
            n = sum(1 for p, q in links if (((b, p) if inv else (a, p)) in kept_nodes))
            if n > best_n:
                best, best_n = M, n
        if best is None:
            return None
        M3 = np.vstack([best, [0, 0, 1]])
        return np.linalg.inv(M3) if inv else M3

    for nm in names:
        own_kept = {c for (s, c) in kept_nodes if s == nm}
        if not own_kept:
            # Main tissue of this slide was not matched. Only drop pieces positively identified as
            # belonging to a dropped multi-slide cluster (e.g. the same control seen on other slides).
            allc = set(range(1, info[nm]["n"] + 1))
            known_other = {c for c in allc if span[uf.find((nm, c))] >= 2}
            rest = allc - known_other
            info[nm]["keep"] = rest if rest else allc
            info[nm]["reason"] = "main tissue unmatched"
            continue
        keep = set(own_kept)
        for c in range(1, info[nm]["n"] + 1):
            if c in keep:
                continue
            ys, xs = np.where((info[nm]["labels"] == c) & (info[nm]["tissue"] > 0))
            if len(xs) == 0:
                continue
            sel = np.linspace(0, len(xs) - 1, min(500, len(xs))).astype(int)
            pts = np.stack([xs[sel], ys[sel], np.ones(len(sel))], 0)
            lands = []
            for other in names:
                if other == nm:
                    continue
                M = main_transform(nm, other)
                if M is None:
                    continue
                w = (M @ pts)[:2].T
                t = info[other]["tissue"]
                k = max(3, int(round(max(t.shape) * prm["merge_frac"])) | 1)
                t = cv2.dilate(t, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
                inside = (w[:, 0] >= 0) & (w[:, 1] >= 0) & (w[:, 0] < t.shape[1]) & (w[:, 1] < t.shape[0])
                hit = np.zeros(len(w), bool)
                hit[inside] = t[w[inside, 1].astype(int), w[inside, 0].astype(int)] > 0
                lands.append(hit.mean())
            if len(lands) and min(lands) >= prm["land_frac"]:
                keep.add(c)
        info[nm]["keep"] = keep
    return info


def _keep_region(info_nm, pad_frac=0.02):
    """Union of padded bounding boxes of kept components."""
    lab = info_nm["labels"]
    reg = np.zeros(lab.shape, np.uint8)
    pad = int(round(max(lab.shape) * pad_frac))
    for c in info_nm["keep"]:
        ys, xs = np.where(lab == c)
        if len(xs):
            reg[max(0, ys.min() - pad):ys.max() + pad + 1, max(0, xs.min() - pad):xs.max() + pad + 1] = 255
    return reg


def find_shared_tissue_masks(valis_obj, processor_dict, params=None):
    """Hook for ``Valis.process_imgs``.

    Returns
    -------
    keep_masks : dict
        slide name -> (mask for ``get_roi_for_processing`` at ``Slide.image`` shape,
        keep region uint8 at ``Slide.image`` shape, or None if unchanged).
        For changed slides the mask is the union of padded bounding boxes of the kept
        pieces (VALIS' default brightfield masks are bounding boxes too). Unchanged
        slides get the processor mask that was computed anyway, so it is not recomputed.
        An empty dict means "no change".
    """
    from . import slide_tools

    slides, proc_masks = {}, {}
    for nm, slide_obj in valis_obj.slide_dict.items():
        processing_cls, processing_kwargs = processor_dict[nm]
        level = max(0, slide_tools.get_level_idx(slide_obj.slide_dimensions_wh, valis_obj.max_processed_image_dim_px) - 1)
        proc = processing_cls(image=slide_obj.image, src_f=slide_obj.src_f, level=level,
                              series=slide_obj.series, reader=slide_obj.reader)
        try:
            processed = proc.process_image(**processing_kwargs)
        except TypeError:
            processed = proc.process_image()
        processed = cv2.normalize(np.asarray(processed, dtype=np.float32), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        shape_rc = slide_obj.image.shape[:2]
        if processed.shape[:2] != shape_rc:
            processed = cv2.resize(processed, shape_rc[::-1], interpolation=cv2.INTER_AREA)
        pmask = proc.create_mask()
        if pmask.shape[:2] != shape_rc:
            pmask = cv2.resize(pmask, shape_rc[::-1], interpolation=cv2.INTER_NEAREST)
        proc_masks[nm] = pmask
        slides[nm] = (processed, pmask)

    try:
        info = find_shared_components(slides, params)
    except Exception as e:  # never break registration because of this optional step
        valtils.print_warning(f"Tissue component filtering failed ({e}); using full masks")
        return {}

    out, summary = {}, {}
    for nm, d in info.items():
        dropped = sorted(set(range(1, d["n"] + 1)) - d["keep"])
        summary[nm] = {"n_components": d["n"], "kept": sorted(d["keep"]), "dropped": dropped,
                       "span": d.get("comp_span"), "links": d.get("pair_links")}
        # only act if a dropped piece is actually inside the mask VALIS would use
        # and only if it would extend the mask beyond the kept tissue (pieces inside the kept
        # tissue's bounding box, e.g. debris, do not change a bounding-box mask)
        pm_ = proc_masks[nm] > 0
        region = _keep_region(d)
        relevant = [c for c in dropped if pm_[d["labels"] == c].mean() > 0.1
                    and (region[d["labels"] == c] == 0).mean() > 0.5]
        summary[nm]["dropped_in_mask"] = relevant
        if not relevant or region.max() == 0:
            continue
        out[nm] = (region, region)
    valis_obj.tissue_components_summary = summary
    if out:
        print(f"Dropping unmatched tissue (e.g. control tissue) in: {sorted(out)}")
        for nm in proc_masks:
            if nm not in out:
                out[nm] = (proc_masks[nm], None)
        _save_debug(valis_obj, info)
    return out


def apply_keep_region(mask, keep):
    """Restrict a mask (any size) to the keep region found at thumbnail size."""
    if keep is None or keep[1] is None:
        return mask
    region = keep[1]
    if region.shape[:2] != mask.shape[:2]:
        region = cv2.resize(region, mask.shape[:2][::-1], interpolation=cv2.INTER_NEAREST)
    new = mask.copy()
    new[region == 0] = 0
    return new if new.max() > 0 else mask


def _save_debug(valis_obj, info):
    try:
        d = os.path.join(valis_obj.mask_dir)
        os.makedirs(d, exist_ok=True)
        for nm, inf in info.items():
            img = valis_obj.slide_dict[nm].image
            if img.ndim == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            img = np.ascontiguousarray(img[..., :3]).astype(np.uint8).copy()
            for c in range(1, inf["n"] + 1):
                ys, xs = np.where(inf["labels"] == c)
                col = (0, 170, 0) if c in inf["keep"] else (220, 0, 0)
                cv2.rectangle(img, (int(xs.min()), int(ys.min())), (int(xs.max()), int(ys.max())), col, 3)
            warp_tools.save_img(os.path.join(d, f"{nm}_components.png"), img)
    except Exception:
        pass
