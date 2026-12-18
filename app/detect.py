"""Find business cards in a photo or scan.

A card is a bright-ish rectangle with card proportions (≈1.65:1). Images differ in what
separates cards from their surroundings, so several boundary maps are tried and the one
yielding the most consistent set of card-shaped regions wins:

  gap-otsu  dark desk: pixels darker than the Otsu threshold are background
  gap-mid   grey table + white card: threshold halfway between border and centre brightness
  +lines    the same plus long straight edges (card borders, seams)
  lines     long straight edges only (white scanner page with card outlines)

Cards lying almost edge to edge come out as one region about k times the typical card
area; such regions are split into a rows x cols grid whose cells have card proportions,
cutting along the darkest seam.

Tuned on real phone photos (single cards on grey/white tables, 8 cards on a dark desk)
and synthetic scans. Cards packed with no gap on a white scan are not separable this way;
the review screen lets a person redraw the boxes for those.
"""
from __future__ import annotations

import logging

import cv2
import numpy as np

from . import cardnet

log = logging.getLogger("cards.detect")
WORK = 1000          # working resolution (long side, px)
MIN_AREA = 0.012     # of the image
CARD_AR = (1.25, 2.2)
MODEL_CONF = 0.85    # learned finder: least mean "inside a card" probability for a box
MAX_SCAN_CARD = 0.25  # on a flatbed scan one card covers far less than this share of the page


def order_corners(pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    s = pts.sum(1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]], np.float32)


def _rect_ar(rect) -> float:
    rw, rh = rect[1]
    return max(rw, rh) / max(1e-6, min(rw, rh))


def _regions(boundary: np.ndarray) -> list[tuple[float, tuple]]:
    """Connected areas not on the boundary map that look like filled rectangles."""
    h, w = boundary.shape
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.bitwise_not(boundary), connectivity=4)
    out = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < MIN_AREA * h * w:
            continue
        x, y, bw, bh = stats[i, :4]
        mask = (labels[y:y + bh, x:x + bw] == i).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = max(cnts, key=cv2.contourArea) + np.array([x, y])
        area = cv2.contourArea(c)
        rect = cv2.minAreaRect(c)
        rw, rh = rect[1]
        if rw * rh == 0 or area > 0.97 * h * w or area / (rw * rh) < 0.80:
            continue
        out.append((area, rect))
    return out


def _split_line(gray: np.ndarray, quad: np.ndarray, axis: int, frac: float, span: float) -> float:
    """Darkest seam near ``frac`` (0..1) across the quad, along u (axis 0) or v (axis 1)."""
    tl, tr, br, bl = quad
    L = 120
    best, best_f = None, frac
    for f in np.linspace(frac - span, frac + span, 25):
        if axis == 0:
            a, b = tl + f * (tr - tl), bl + f * (br - bl)
        else:
            a, b = tl + f * (bl - tl), tr + f * (br - tr)
        xs = np.clip(np.linspace(a[0], b[0], L), 0, gray.shape[1] - 1).astype(int)
        ys = np.clip(np.linspace(a[1], b[1], L), 0, gray.shape[0] - 1).astype(int)
        v = float(np.mean(gray[ys, xs]))
        if best is None or v < best:
            best, best_f = v, f
    return best_f


def _split(rect, rows: int, cols: int, gray: np.ndarray) -> list[np.ndarray]:
    q = order_corners(cv2.boxPoints(rect))
    tl, tr, br, bl = q
    us = [0.0] + [_split_line(gray, q, 0, c / cols, 0.12 / cols) for c in range(1, cols)] + [1.0]
    vs = [0.0] + [_split_line(gray, q, 1, r / rows, 0.12 / rows) for r in range(1, rows)] + [1.0]

    def pt(u, v):
        top = tl + u * (tr - tl)
        bot = bl + u * (br - bl)
        return top + v * (bot - top)

    cells = []
    for r in range(rows):
        for c in range(cols):
            cells.append(np.array([pt(us[c], vs[r]), pt(us[c + 1], vs[r]),
                                   pt(us[c + 1], vs[r + 1]), pt(us[c], vs[r + 1])], np.float32))
    return cells


def _resolve(regions, gray) -> list[np.ndarray]:
    """Card-shaped regions as quads; regions ≈ k cards big are split into a grid
    (but never a region running into two frame edges: that is background between cards)."""
    gh, gw = gray.shape[:2]
    singles = [(a, r) for a, r in regions if CARD_AR[0] <= _rect_ar(r) <= CARD_AR[1]]
    quads = [order_corners(cv2.boxPoints(r)) for _, r in singles]
    if not singles:
        return quads
    A = float(np.median([a for a, _ in singles]))
    r0 = float(np.median([_rect_ar(r) for _, r in singles]))
    for area, rect in regions:
        if (area, rect) in singles:
            continue
        k = round(area / A)
        if k < 2 or k > 12 or abs(area / A - k) > 0.35:
            continue
        q = order_corners(cv2.boxPoints(rect))
        if _frame_sides(q, gh, gw) >= 2:
            continue
        wl, hl = np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[3] - q[0])
        best = None
        for rows in range(1, k + 1):
            if k % rows:
                continue
            cols = k // rows
            cw, ch = wl / cols, hl / rows
            err = abs(max(cw, ch) / min(cw, ch) - r0) / r0
            if err < 0.18 and (best is None or err < best[0]):
                best = (err, rows, cols)
        if best:
            quads += _split(rect, best[1], best[2], gray)
    return quads


def _outline_regions(blur: np.ndarray) -> list[tuple[float, tuple]]:
    """Cards with a visible outline on a white scan: outer contours of the closed edge map
    (text inside a card is enclosed by its outline and does not matter)."""
    h, w = blur.shape
    edges = cv2.Canny(blur, 20, 60)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2)
    cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cnts:
        area = cv2.contourArea(c)
        if not (MIN_AREA * h * w <= area <= 0.97 * h * w):
            continue
        rect = cv2.minAreaRect(c)
        rw, rh = rect[1]
        if rw * rh and area / (rw * rh) >= 0.85:
            out.append((area, rect))
    return out


def _watershed_regions(small: np.ndarray, blur: np.ndarray, bmed: float, paper: float) -> list[tuple[float, tuple]]:
    """Uneven lighting (white card on a grey table, shadow across the card): seed "card" at the
    brightest paper, seed "background" along the image border, and let the flood meet at the
    strongest edge in between, which is the card outline."""
    h, w = blur.shape
    core = (blur > bmed + 0.8 * (paper - bmed)).astype(np.uint8) * 255
    core = cv2.morphologyEx(core, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))  # join paper split by text
    core = cv2.erode(core, np.ones((9, 9), np.uint8), iterations=2)
    n, lab, st, _ = cv2.connectedComponentsWithStats(core)
    markers = np.zeros((h, w), np.int32)
    k = 2
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= 0.003 * h * w:
            markers[lab == i] = k
            k += 1
    if k == 2:
        return []
    m = max(4, int(0.015 * min(h, w)))
    edge_band = np.zeros((h, w), bool)
    edge_band[:m], edge_band[-m:], edge_band[:, :m], edge_band[:, -m:] = True, True, True, True
    markers[edge_band & (markers == 0)] = 1
    img3 = small if small.ndim == 3 else cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
    ws = cv2.watershed(img3, markers)
    bnd = np.where((ws == 1) | (ws == -1), 255, 0).astype(np.uint8)
    return _regions(bnd)


def _dedupe(quads: list[np.ndarray]) -> list[np.ndarray]:
    """A box lying mostly inside a bigger one is a printed frame/panel on that card, not
    another card: keep the bigger box."""
    order = sorted(quads, key=lambda q: -cv2.contourArea(q))
    kept: list[np.ndarray] = []
    for q in order:
        a = cv2.contourArea(q)
        if a <= 0:
            continue
        inside = False
        for k in kept:
            inter, _ = cv2.intersectConvexConvex(np.asarray(q, np.float32), np.asarray(k, np.float32))
            if inter >= 0.8 * a:
                inside = True
                break
        if not inside:
            kept.append(q)
    return kept


def _frame_sides(q, h, w) -> int:
    m = 0.015 * max(h, w)
    xs, ys = q[:, 0], q[:, 1]
    return int(xs.min() < m) + int(ys.min() < m) + int(xs.max() > w - 1 - m) + int(ys.max() > h - 1 - m)


def _score(quads, h, w) -> float:
    """Area covered by plausible cards. A region running into two or more edges of the frame is
    almost always background leaking in (a real card rarely touches two sides), so it counts little."""
    if not quads:
        return 0.0
    areas = np.array([cv2.contourArea(q) for q in quads])
    # touching two frame edges: probably leaked background (0.3); and if it also covers most of
    # the picture it is the table/page itself (e.g. a grid-patterned desk), worth nothing
    weight = np.array([(0.0 if a > 0.6 * h * w else 0.3) if _frame_sides(q, h, w) >= 2 else 1.0
                       for q, a in zip(quads, areas)])
    med = float(np.median(areas))
    good = areas >= 0.45 * med  # much smaller than the typical card = a fragment
    return float((areas * weight)[good].sum()) / (h * w) - 0.02 * int((~good).sum())


def _line_mask(segs, lens, h, w, min_frac):
    m = np.zeros((h, w), np.uint8)
    for (x1, y1, x2, y2), L in zip(segs, lens):
        if L >= min_frac * min(h, w):
            cv2.line(m, (int(x1), int(y1)), (int(x2), int(y2)), 255, 3)
    return m


TYPICAL_AR = 1.65   # 90 x 54 mm


def _split_by_shape(regions, gray) -> list[np.ndarray]:
    """When no region has card proportions (every card fused with its neighbour: plain white
    cards side by side with no seam), cut regions that are 2 or 3 cards long into lying cards.
    Longer runs, or cuts that would give standing cards, are more likely blank paper the model
    took for card, so they are left alone."""
    if any(CARD_AR[0] <= _rect_ar(r) <= CARD_AR[1] for _, r in regions):
        return []  # there is a typical card: _resolve splits by area
    out = []
    for _, rect in regions:
        q = order_corners(cv2.boxPoints(rect))
        wu, hv = np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[3] - q[0])  # width, height on the page
        for k in (2, 3):
            for rows, cols in ((1, k), (k, 1)):
                cw, ch = wu / cols, hv / rows
                if cw >= ch and abs(cw / max(ch, 1e-6) - TYPICAL_AR) / TYPICAL_AR < 0.15:
                    out += _split(rect, rows, cols, gray)
                    break
            else:
                continue
            break
    return out


def _model_quads(img: np.ndarray, s: float, blur: np.ndarray) -> list[np.ndarray] | None:
    """Boxes from the learned finder (app/cardnet.py) in working coordinates; None without a model."""
    if not cardnet.available():
        return None
    try:
        found = cardnet.detect(img, keep_all=True)
    except Exception:  # a broken model file must not stop the scan: the classic way still works
        log.exception("card model failed")
        return None
    h, w = blur.shape[:2]
    regions = []
    for q, conf in found:
        q = (np.asarray(q, np.float32) * s).astype(np.float32)
        a = float(cv2.contourArea(q))
        # unsure or tiny boxes are mostly table texture (real cards score 0.9+)
        if conf >= MODEL_CONF and a >= MIN_AREA * h * w:
            regions.append((a, cv2.minAreaRect(q)))
    quads = _dedupe(_resolve(regions, blur) + _split_by_shape(regions, blur))
    if len(quads) < 2:
        return quads
    # a card cut off by the edge of the scan (only part of it on the page) is not worth reading
    areas =[cv2.contourArea(q) for q in quads]
    med = float(np.median(areas))
    return [q for q, a in zip(quads, areas) if a >= 0.45 * med and not (a < 0.8 * med and cardnet._at_edge(q, h, w))]


def _inter(a, b) -> float:
    return float(cv2.intersectConvexConvex(np.asarray(a, np.float32), np.asarray(b, np.float32))[0])


def _merge_model(boxes: list, model: list, scanner: bool, page_area: float) -> tuple[list, int]:
    """Combine the classic boxes [(quad, from_model)] with the learned finder's boxes.

    * a classic box holding two or more model boxes of about the same size that fill it -> those
      (cards lying together that the classic maps ran into one)
    * on a flatbed scan (white page) a classic box matching one model box becomes the model's box,
      and model boxes outside every classic box are new cards (cards pushed together that the
      classic maps did not see at all)
    * on a photo of a desk a single card keeps its classic box, and extra model boxes are dropped:
      there the model sometimes takes a drop shadow or the table for card, or wood grain for a card.
    Returns the boxes and how many came from the model."""
    out, used, changed = [], set(), 0
    areas = [cv2.contourArea(m) for m in model]
    for c, src in boxes:
        ca = cv2.contourArea(c)
        inside = [(j, _inter(c, m)) for j, m in enumerate(model) if j not in used]
        inside = [(j, it) for j, it in inside if it >= 0.7 * areas[j]]
        sizes = [areas[j] for j, _ in inside]
        # ... and they must account for the whole box: if what is left over could hold another
        # card (the model found 3 of 4), keep the big box rather than lose that card
        if (len(inside) >= 2 and max(sizes) <= 1.5 * min(sizes)
                and sum(sizes) >= 0.7 * ca and ca - sum(sizes) < 0.5 * min(sizes)):
            out += [(model[j], True) for j, _ in inside]
            used.update(j for j, _ in inside)
            changed += len(inside)
            continue
        if scanner and len(inside) == 1:
            j, it = inside[0]
            if it / (ca + areas[j] - it) >= 0.7:
                out.append((model[j], True))
                used.add(j)
                changed += 1
                continue
        out.append((c, src))
    if scanner:
        for j, m in enumerate(model):
            if j in used or areas[j] > MAX_SCAN_CARD * page_area:
                continue  # a quarter of a scanned page is not one card (white paper read as card)
            if all(_inter(m, o) < 0.2 * min(areas[j], cv2.contourArea(o)) for o, _ in out):
                out.append((m, True))
                changed += 1
    return out, changed


def _tiles_page(model: list, page_area: float) -> bool:
    """Cards packed edge to edge and cropped tight: no background is left, so the classic maps
    find nothing (and a dark card on the border makes it look unlike a scan). Trust the learned
    finder only when its boxes look like that: several, equal-sized, apart, filling the picture."""
    if len(model) < 4:
        return False
    areas = [cv2.contourArea(m) for m in model]
    return (sum(areas) >= 0.8 * page_area and max(areas) <= 1.5 * min(areas)
            and all(_inter(a, b) < 0.15 * min(areas) for i, a in enumerate(model) for b in model[:i]))


def detect_quads(img: np.ndarray, debug: list | None = None, use_model: bool = True) -> list[np.ndarray]:
    """Card corner quads (tl, tr, br, bl) in ``img`` pixel coordinates, reading order."""
    H, W = img.shape[:2]
    s = min(1.0, WORK / max(H, W))
    if min(int(H * s), int(W * s)) < 32:
        return []  # too small (or too thin once scaled) to hold a readable card
    small = cv2.resize(img, (int(W * s), int(H * s)), interpolation=cv2.INTER_AREA) if s < 1 else img
    h, w = small.shape[:2]
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    frame = np.zeros((h, w), np.uint8)
    cv2.rectangle(frame, (0, 0), (w - 1, h - 1), 255, 2)

    border = np.concatenate([blur[:6].ravel(), blur[-6:].ravel(), blur[:, :6].ravel(), blur[:, -6:].ravel()])
    bmed = float(np.median(border))
    cmed = float(np.median(blur[h // 4: 3 * h // 4, w // 4: 3 * w // 4]))
    otsu, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    edges = cv2.Canny(blur, 25, 75)
    raw = cv2.HoughLinesP(edges, 1, np.pi / 360, threshold=50, minLineLength=int(0.10 * min(h, w)), maxLineGap=6)
    segs = np.asarray(raw).reshape(-1, 4) if raw is not None else np.zeros((0, 4))
    lens = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1]) if len(segs) else np.zeros(0)

    maps: dict[str, np.ndarray] = {}
    gaps = []
    if bmed < otsu:
        gaps.append(("otsu", otsu))
    if cmed - bmed > 12:
        gaps.append(("mid", (bmed + cmed) / 2))
    # paper is the brightest large area: estimate it from a high percentile, so uneven table
    # lighting (bright patches between table and card brightness) stays on the background side
    paper = float(np.percentile(blur[h // 6: 5 * h // 6, w // 6: 5 * w // 6], 85))
    if paper - bmed > 25:
        gaps.append(("bright", bmed + 0.6 * (paper - bmed)))
    for name, t in gaps:
        dark = cv2.morphologyEx((blur < t).astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        maps[f"gap-{name}"] = dark | frame
        maps[f"gap-{name}+lines"] = dark | frame | _line_mask(segs, lens, h, w, 0.25)
    maps["lines10"] = _line_mask(segs, lens, h, w, 0.10) | frame
    maps["lines25"] = _line_mask(segs, lens, h, w, 0.25) | frame

    candidates = {name: (lambda b=bnd: _regions(b)) for name, bnd in maps.items()}
    candidates["outline"] = lambda: _outline_regions(blur)
    if paper - bmed > 15:
        candidates["watershed"] = lambda: _watershed_regions(small, blur, bmed, paper)

    best = (0.0, "none", [])
    for name, regions in candidates.items():
        quads = _dedupe(_resolve(regions(), blur))
        sc = _score(quads, h, w)
        if debug is not None:
            debug.append((name, len(quads), round(sc, 3)))
        if sc > best[0] + 1e-6:
            best = (sc, name, quads)
    chosen = best[2]
    if len(chosen) == 1 and _frame_sides(chosen[0], h, w) >= 2:
        chosen = []  # "the card is the whole picture": nothing was really found
    # classic boxes: give back the boundary line thickness
    boxes = [(q.mean(0) + (q - q.mean(0)) * 1.01, False) for q in chosen]
    name = best[1]
    mq = _model_quads(img, s, blur) if use_model else None
    if mq:
        boxes, changed = _merge_model(boxes, mq, is_scanner_page(img), float(h * w))
        if not boxes and _tiles_page(mq, float(h * w)):
            boxes, changed = [(m, True) for m in mq], len(mq)
        if changed:
            name = f"{name}+model" if chosen else "model"
        if debug is not None:
            debug.append(("model", len(mq), changed))
    if debug is not None:
        debug.append(("chosen", name))
    out = [np.clip(q / s, 0, [W - 1, H - 1]).astype(np.float32) for q, _ in boxes]
    # reading order: rows top to bottom (by centre), then left to right
    if out:
        hs = np.median([np.linalg.norm(q[3] - q[0]) for q in out])
        out.sort(key=lambda q: (round(float(q[:, 1].mean()) / (0.6 * hs)), float(q[:, 0].mean())))
    return out


def is_scanner_page(img: np.ndarray) -> bool:
    """White, uniform border (a flatbed scan) as opposed to a phone photo of a desk."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    b = np.concatenate([g[:10].ravel(), g[-10:].ravel(), g[:, :10].ravel(), g[:, -10:].ravel()])
    return float(np.median(b)) >= 225 and float(np.percentile(b, 10)) >= 180
