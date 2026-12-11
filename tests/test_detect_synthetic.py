"""Card detection edge cases found in review (synthetic, run anywhere)."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

import make_samples
from app import detect


def _card(name="card_b", inner_frame=0):
    img = np.array(make_samples.render_card(name))[:, :, ::-1].copy()
    if inner_frame:
        h, w = img.shape[:2]
        cv2.rectangle(img, (inner_frame, inner_frame), (w - inner_frame, h - inner_frame), (110, 110, 110), 3)
    return img


def _on_table(card, table, x=500, y=400):
    out = table.copy()
    h, w = card.shape[:2]
    out[y:y + h, x:x + w] = card
    return out


def _grey_table(W=2000, H=1400):
    rng = np.random.default_rng(5)
    return np.clip(150 + rng.normal(0, 4, (H, W, 3)), 0, 255).astype(np.uint8)


def _grid_table(W=2000, H=1400, step=40):
    t = np.full((H, W, 3), 225, np.uint8)
    for x in range(0, W, step):
        cv2.line(t, (x, 0), (x, H - 1), (185, 185, 185), 2)
    for y in range(0, H, step):
        cv2.line(t, (0, y), (W - 1, y), (185, 185, 185), 2)
    return t


def _iou_box(q, x0, y0, x1, y1):
    qx0, qy0 = q[:, 0].min(), q[:, 1].min()
    qx1, qy1 = q[:, 0].max(), q[:, 1].max()
    ix = max(0, min(qx1, x1) - max(qx0, x0))
    iy = max(0, min(qy1, y1) - max(qy0, y0))
    inter = ix * iy
    return inter / ((qx1 - qx0) * (qy1 - qy0) + (x1 - x0) * (y1 - y0) - inter)


@pytest.mark.parametrize("inset", [30, 60])
def test_inner_frame_is_not_a_second_card(inset):
    img = _on_table(_card(inner_frame=inset), _grey_table())
    quads = detect.detect_quads(img)
    assert len(quads) == 1
    assert _iou_box(quads[0], 500, 400, 1550, 1000) > 0.85


def test_full_frame_card_with_inner_frame_stays_one_piece():
    quads = detect.detect_quads(_card(inner_frame=40))
    assert len(quads) <= 1  # one card, or "nothing found" -> the whole image is used as the card


def test_small_card_on_grid_patterned_desk():
    img = _on_table(_card(), _grid_table(), x=700, y=500)
    quads = detect.detect_quads(img)
    assert len(quads) == 1
    assert _iou_box(quads[0], 700, 500, 1750, 1100) > 0.85


def _rect(x0, y0, x1, y1):
    return np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


def test_merge_rules_for_the_learned_finder():
    """How the model's boxes are combined with the classic ones (no model file needed)."""
    classic = [(_rect(100, 100, 500, 350), False)]
    two = [_rect(100, 100, 300, 350), _rect(300, 100, 500, 350)]  # the classic box holds two cards
    for scanner in (True, False):
        out, n = detect._merge_model(classic, two, scanner, 1000 * 1000)
        assert n == 2 and len(out) == 2
    close = [_rect(110, 100, 500, 380)]  # one card, model box a bit different (e.g. took the shadow)
    out, _ = detect._merge_model(classic, close, False, 1000 * 1000)
    assert out[0][1] is False  # photo: the classic box stays
    out, _ = detect._merge_model(classic, close, True, 1000 * 1000)
    assert out[0][1] is True   # flatbed scan: the model's box
    extra = [_rect(600, 600, 900, 780)]  # a card the classic maps did not see
    assert len(detect._merge_model(classic, extra, True, 1000 * 1000)[0]) == 2
    assert len(detect._merge_model(classic, extra, False, 1000 * 1000)[0]) == 1  # photo: not trusted
    huge = [_rect(0, 400, 1000, 1000)]  # 60 % of a scanned page is paper, not a card
    assert len(detect._merge_model(classic, huge, True, 1000 * 1000)[0]) == 1
    uneven = [_rect(100, 100, 420, 350), _rect(420, 100, 500, 350)]  # pieces of very different size
    out, n = detect._merge_model(classic, uneven, False, 1000 * 1000)
    assert n == 0 and len(out) == 1
    block = [(_rect(0, 0, 800, 500), False)]  # 2 x 2 cards seen as one box; the model found 3 of them
    three = [_rect(0, 0, 400, 250), _rect(400, 0, 800, 250), _rect(0, 250, 400, 500)]
    for scanner in (True, False):
        out, n = detect._merge_model(block, three, scanner, 1000 * 1000)
        assert n == 0 and len(out) == 1  # keep the box with all four rather than lose one


@pytest.mark.parametrize("shape", [(1, 1, 3), (20, 30, 3), (31, 400, 3), (40, 40000, 3), (50000, 32, 3)])
def test_tiny_images_give_no_boxes(shape):
    assert detect.detect_quads(np.full(shape, 200, np.uint8)) == []


def test_three_cards_in_a_row_with_small_gaps():
    table = np.full((1400, 3600, 3), 45, np.uint8)
    x = 120
    for name in ("card_a", "card_b", "card_c"):
        c = _card(name)
        table[400:400 + c.shape[0], x:x + c.shape[1]] = c
        x += c.shape[1] + 12
    assert len(detect.detect_quads(table)) == 3
