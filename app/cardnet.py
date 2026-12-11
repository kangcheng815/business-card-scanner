"""Learned card finder, for cards packed edge to edge.

A small segmentation network (trained on synthetic pages by training/train.py, see
training/README.md) marks, for every pixel, ``mask`` = part of a card and ``core`` = well inside a
card (the card shrunk by 12 % of its short side). Cores of cards that touch stay apart, so
counting cores counts cards; each card's box is then grown back from its core over the mask.

Runs on the CPU with onnxruntime. Without the model file the program works as before.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path

import cv2
import numpy as np

MODEL_PATH = Path(os.environ.get("CARDS_MODEL") or Path(__file__).with_name("models") / "card_seg.onnx")
SIDE = 1024        # long side the network sees (as in training)
STRIDE = 64        # the network halves the size 6 times
CORE = 0.12        # core = card shrunk by this x short side (training/synth.py)
CARD_AR = (1.2, 2.3)

_session = None
_broken: str | None = None   # a model file that failed to load is not tried again on every page
_lock = threading.Lock()


def available() -> bool:
    return MODEL_PATH.exists() and _broken != str(MODEL_PATH)


def _get_session():
    global _session, _broken
    with _lock:
        if _session is None:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 4
            opts.log_severity_level = 3
            try:
                _session = ort.InferenceSession(str(MODEL_PATH), opts, providers=["CPUExecutionProvider"])
            except Exception:
                _broken = str(MODEL_PATH)
                raise
    return _session


def prepare(img: np.ndarray, side: int = SIDE) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Network input (1, 3, H, W) float32, the scale used, and the unpadded size."""
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    H, W = img.shape[:2]
    s = side / max(H, W)
    small = cv2.resize(img, (max(1, round(W * s)), max(1, round(H * s))),
                       interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    h, w = small.shape[:2]
    padded = cv2.copyMakeBorder(small, 0, -h % STRIDE, 0, -w % STRIDE, cv2.BORDER_REPLICATE)
    x = (padded.astype(np.float32) / 255.0 - 0.5) / 0.25
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None]), s, (h, w)


def predict(img: np.ndarray, side: int = SIDE) -> tuple[np.ndarray, np.ndarray, float]:
    """(mask probability, core probability) at the working scale, and that scale."""
    x, s, (h, w) = prepare(img, side)
    out = _get_session().run(None, {"image": x})[0][0, :, :h, :w]
    prob = 1.0 / (1.0 + np.exp(-out))
    return prob[0], prob[1], s


def _box(rect) -> np.ndarray:
    return cv2.boxPoints(rect).astype(np.float32)


def _fill(pts: np.ndarray) -> tuple[float, tuple]:
    """How much of its tightest rectangle a set of pixels fills, and that rectangle."""
    r = cv2.minAreaRect(pts.astype(np.float32))
    return len(pts) / max(1.0, (r[1][0] + 1) * (r[1][1] + 1)), r


def _card_rect(core_rect) -> tuple:
    """The card rectangle around a core rectangle."""
    (cx, cy), (wc, hc), ang = core_rect
    m = CORE * min(wc, hc) / (1 - 2 * CORE)
    return (cx, cy), (wc + 2 * m, hc + 2 * m), ang


def _ar(rect) -> float:
    a, b = rect[1]
    return max(a, b) / max(1e-6, min(a, b))


def _nearest(seeds: np.ndarray, within: np.ndarray) -> np.ndarray:
    """Label every pixel of ``within`` with the nearest seed label.

    Per-pixel labels: seeds of different cards may touch (halves of a split blob), and a
    connected-component labelling would run them together."""
    _, dl = cv2.distanceTransformWithLabels((seeds == 0).astype(np.uint8), cv2.DIST_L2, 5,
                                            labelType=cv2.DIST_LABEL_PIXEL)
    lut = np.zeros(int(dl.max()) + 1, np.int32)
    on = seeds > 0
    lut[dl[on]] = seeds[on]
    return lut[dl] * (within > 0)


def _split(comp: np.ndarray, prob: np.ndarray, typical: float) -> np.ndarray | None:
    """Cores of touching cards joined by a bridge: keep only the surest pixels (or erode) until
    they come apart, then give every pixel back to the nearer part. None if it does not split
    into rectangles (or, for a blob the size of several cards, into card-sized pieces)."""
    area = int(comp.sum())
    oversized = area > 1.5 * typical
    trials = [(prob > t) & (comp > 0) for t in (0.6, 0.7, 0.8, 0.9, 0.95, 0.98)]
    trials += [cv2.erode(comp, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
               for r in (3, 5, 8, 12, 16)]
    for sub in trials:
        n, lab, st, _ = cv2.connectedComponentsWithStats(sub.astype(np.uint8), connectivity=4)
        parts = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 0.12 * area]
        if len(parts) < 2:
            continue
        seeds = np.zeros(comp.shape, np.int32)
        for k, i in enumerate(parts, 1):
            seeds[lab == i] = k
        lab2 = _nearest(seeds, comp)
        ks = range(1, len(parts) + 1)
        fills = [_fill(np.argwhere(lab2 == k)[:, ::-1])[0] for k in ks]
        if min(fills) >= 0.85:
            return lab2
        sizes = [int((lab2 == k).sum()) for k in ks]
        if oversized and min(fills) >= 0.75 and all(0.5 * typical <= s <= 1.6 * typical for s in sizes):
            return lab2
    return None


def _instances(core: np.ndarray, min_px: float, prob: np.ndarray) -> np.ndarray:
    """Label image of card cores: thin bridges between neighbours cut, two halves of one card
    (a seam-like colour change across it) put back together."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(core, connectivity=4)
    comps = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= min_px]
    if not comps:
        return np.zeros(core.shape, np.int32)
    med = float(np.median([st[i, cv2.CC_STAT_AREA] for i in comps]))
    out = np.zeros(core.shape, np.int32)
    nxt = 1
    for i in comps:
        x, y, bw, bh, a = st[i]
        roi = (lab[y:y + bh, x:x + bw] == i).astype(np.uint8)
        fill, _ = _fill(np.argwhere(roi)[:, ::-1])
        parts = _split(roi, prob[y:y + bh, x:x + bw], med) if (fill < 0.88 or a > 1.5 * med) else None
        view = out[y:y + bh, x:x + bw]
        if parts is None:
            view[roi > 0] = nxt
            nxt += 1
        else:
            for k in range(1, int(parts.max()) + 1):
                view[parts == k] = nxt
                nxt += 1

    # halves: two pieces each well below the typical size whose union is one card-shaped core
    ids = list(range(1, nxt))
    pts = {k: np.argwhere(out == k)[:, ::-1] for k in ids}
    sizes = {k: len(p) for k, p in pts.items()}
    typical = float(np.median(list(sizes.values())))
    small = [k for k in ids if sizes[k] < 0.7 * typical]
    merged = set()
    for a_i, a in enumerate(small):
        for b in small[a_i + 1:]:
            if a in merged or b in merged:
                continue
            both = np.concatenate([pts[a], pts[b]])
            fill, rect = _fill(both)
            card = _card_rect(rect)
            if fill >= 0.75 and CARD_AR[0] <= _ar(card) <= CARD_AR[1] and 0.75 * typical <= len(both) <= 1.3 * typical:
                out[out == b] = a
                pts[a] = both
                merged.add(b)
    return out


def quads_from_maps(mask_p: np.ndarray, core_p: np.ndarray, min_area: float = 0.004,
                    keep_all: bool = False) -> list[tuple[np.ndarray, float]]:
    """Card boxes (4 corners, map pixels) with a confidence each, from the two probability maps.

    Cards cut off by the page edge (only a strip visible) and fragments much smaller than the
    typical card are dropped, unless ``keep_all`` (the caller filters)."""
    h, w = mask_p.shape
    core = cv2.morphologyEx((core_p > 0.5).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    markers = _instances(core, 0.4 * min_area * h * w, core_p)
    if markers.max() == 0:
        return []
    keep = list(range(1, int(markers.max()) + 1))
    # every pixel belongs to its nearest core: the split between touching cards falls midway
    # between their cores, which is where the seam is
    owner = _nearest(markers, np.ones_like(markers))
    card = mask_p > 0.5

    out = []
    for k in keep:
        ys, xs = np.nonzero(markers == k)
        if len(xs) == 0:
            continue
        pts = np.stack([xs, ys], 1).astype(np.float32)
        (cx, cy), (wc, hc), ang = cv2.minAreaRect(pts)
        m = CORE * min(wc, hc) / (1 - 2 * CORE)   # how far the card edge lies beyond the core
        grown = ((cx, cy), (wc + 2 * m, hc + 2 * m), ang)
        best = grown
        # refine on the mask: this card's pixels near its core
        x0, y0 = int(max(0, xs.min() - 2 * m)), int(max(0, ys.min() - 2 * m))
        x1, y1 = int(min(w, xs.max() + 2 * m + 1)), int(min(h, ys.max() + 2 * m + 1))
        reg = (card[y0:y1, x0:x1] & (owner[y0:y1, x0:x1] == k)).astype(np.uint8)
        lim = np.zeros_like(reg)
        cv2.fillPoly(lim, [np.round(_box(((cx - x0, cy - y0), (wc + 3 * m, hc + 3 * m), ang))).astype(np.int32)], 1)
        reg &= lim
        cnts, _ = cv2.findContours(reg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            c = max(cnts, key=cv2.contourArea) + np.array([x0, y0])
            r = cv2.minAreaRect(c)
            ratio = (r[1][0] * r[1][1]) / max(1e-6, grown[1][0] * grown[1][1])
            if 0.7 <= ratio <= 1.3:
                best = r
        bw, bh = best[1]
        if min(bw, bh) <= 0:
            continue
        conf = float(core_p[markers == k].mean())
        out.append((_box(best), conf, bw * bh, max(bw, bh) / min(bw, bh)))

    if not out:
        return []
    if keep_all:
        return [(q, conf) for q, conf, _, _ in out]
    return drop_partial(out, h, w, min_area)


def _at_edge(q: np.ndarray, h: int, w: int, m: float = 3.0) -> bool:
    return bool(q[:, 0].min() < m or q[:, 1].min() < m or q[:, 0].max() > w - 1 - m or q[:, 1].max() > h - 1 - m)


def drop_partial(out, h, w, min_area=0.004) -> list[tuple[np.ndarray, float]]:
    """Keep whole cards: drop non-card shapes, fragments, and cards cut off by the page edge
    (at the edge and clearly smaller than the typical card on the page)."""
    med = float(np.median([a for _, _, a, ar in out if CARD_AR[0] <= ar <= CARD_AR[1]] or [0]))
    res = []
    for q, conf, area, ar in out:
        if not (CARD_AR[0] <= ar <= CARD_AR[1]) or area < min_area * h * w:
            continue  # a strip of a card cut off by the page edge, or a fragment
        if med and (area < 0.45 * med or (area < 0.8 * med and _at_edge(q, h, w))):
            continue
        res.append((q, conf))
    return res


def detect(img: np.ndarray, side: int = SIDE, keep_all: bool = False) -> list[tuple[np.ndarray, float]]:
    """Card boxes in ``img`` pixel coordinates (clipped to the image), with a confidence
    (mean core probability)."""
    mask_p, core_p, s = predict(img, side)
    H, W = img.shape[:2]
    return [(np.clip(q / s, 0, [W - 1, H - 1]).astype(np.float32), c)
            for q, c in quads_from_maps(mask_p, core_p, keep_all=keep_all)]
