"""The learned card finder (app/cardnet.py, trained by training/train.py).

Main case: cards pushed together edge to edge on a white flatbed scan, which the classic
boundary maps cannot separate. Skipped when the model file is not there.
"""
from __future__ import annotations

import cv2
import numpy as np
import pytest

import make_samples
from app import cardnet, detect

pytestmark = pytest.mark.skipif(not cardnet.available(), reason="no trained model file")

NAMES = ["card_a", "card_b", "card_c", "card_d", "card_e", "card_f", "card_g", "card_h"]


def _card(name, w=531, h=330):
    img = np.array(make_samples.render_card(name))[:, :, ::-1]
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


def _packed_page(names, cols=2, gap=0, seams=True, x0=60, y0=50):
    """150 dpi A4 page, cards touching; a faint shadow line on some seams like a real scan."""
    page = np.full((1754, 1240, 3), 255, np.uint8)
    boxes = []
    rng = np.random.default_rng(3)
    for i, n in enumerate(names):
        r, c = divmod(i, cols)
        x, y = x0 + c * (531 + gap), y0 + r * (330 + gap)
        page[y:y + 330, x:x + 531] = _card(n)
        boxes.append((x, y, x + 531, y + 330))
        if seams and rng.random() < 0.6:
            cv2.rectangle(page, (x, y), (x + 530, y + 329), (228, 228, 228), 1)
    return page, boxes


def _iou_box(q, box):
    x0, y0, x1, y1 = box
    qx0, qy0 = q[:, 0].min(), q[:, 1].min()
    qx1, qy1 = q[:, 0].max(), q[:, 1].max()
    ix = max(0, min(qx1, x1) - max(qx0, x0))
    iy = max(0, min(qy1, y1) - max(qy0, y0))
    inter = ix * iy
    return inter / ((qx1 - qx0) * (qy1 - qy0) + (x1 - x0) * (y1 - y0) - inter)


def _matched(quads, boxes, thr=0.8):
    return sum(1 for b in boxes if any(_iou_box(q, b) > thr for q in quads))


def test_eight_cards_packed_edge_to_edge():
    page, boxes = _packed_page(NAMES)
    quads = detect.detect_quads(page)
    assert len(quads) == 8
    assert _matched(quads, boxes) == 8


def test_stacked_cards_without_any_seam_line():
    # one column, no shadow line at all: only where one card's print ends and the next begins
    page, boxes = _packed_page(NAMES[:4], cols=1, seams=False, x0=300)
    quads = detect.detect_quads(page)
    assert len(quads) == 4
    assert _matched(quads, boxes) == 4


@pytest.mark.parametrize("n", [4, 6, 8])
def test_two_columns_without_any_seam_line(n):
    # plain white cards side by side, no shadow: the model sees pairs, cut by card proportions
    page, boxes = _packed_page(NAMES[:n], seams=False)
    quads = detect.detect_quads(page)
    assert len(quads) == n
    assert _matched(quads, boxes, 0.75) == n


def test_blank_paper_next_to_packed_cards_is_not_a_card():
    page, boxes = _packed_page(NAMES[:4], seams=True)  # 2 rows x 2; the lower 2/3 of the page is blank
    quads = detect.detect_quads(page)
    assert len(quads) == 4
    assert all(q[:, 1].max() < 50 + 2 * 330 + 40 for q in quads)


def test_blank_page_has_no_cards():
    assert cardnet.detect(np.full((1754, 1240, 3), 250, np.uint8)) == []


def test_broken_model_file_falls_back_to_classic(tmp_path, monkeypatch):
    bad = tmp_path / "card_seg.onnx"
    bad.write_bytes(b"not a model")
    monkeypatch.setattr(cardnet, "MODEL_PATH", bad)
    monkeypatch.setattr(cardnet, "_session", None)
    monkeypatch.setattr(cardnet, "_broken", None)
    table = np.full((1400, 3600, 3), 45, np.uint8)
    x = 120
    for name in ("card_a", "card_b", "card_c"):
        c = np.array(make_samples.render_card(name))[:, :, ::-1]
        table[400:400 + c.shape[0], x:x + c.shape[1]] = c
        x += c.shape[1] + 40
    dbg = []
    assert len(detect.detect_quads(table, debug=dbg)) == 3
    assert dbg[-1][1] != "model"
    assert not cardnet.available()  # remembered: not loaded again for every page
    assert len(detect.detect_quads(table)) == 3


@pytest.mark.parametrize("rows,cols,found", [(5, 2, 10), (1, 2, 0)])
def test_tight_crop_without_background(monkeypatch, rows, cols, found):
    """Cards filling a picture with a dark border: only the model can see them (a couple of boxes
    are not enough to believe it)."""
    img = np.full((rows * 300, cols * 500, 3), 40, np.uint8)

    def boxes(_img, s, _blur):
        return [np.float32([[c, r], [c + 1, r], [c + 1, r + 1], [c, r + 1]]) * (500 * s, 300 * s)
                for r in range(rows) for c in range(cols)]

    monkeypatch.setattr(detect, "_model_quads", lambda *a: [np.float32(q) for q in boxes(*a)])
    assert len(detect.detect_quads(img)) == found

