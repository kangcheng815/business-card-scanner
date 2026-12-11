"""Card detection on the office's own photos/scans (local only).

The images are not copied into tests/: they are looked up in data/uploads by content hash,
so this test only runs on the machine that has them and skips everywhere else.
Expected counts were checked by eye on 2026-11-27.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import cardnet, detect, ingest  # noqa: E402

NEEDS_MODEL = {"1909f2b9cd21963a"}  # cards packed edge to edge: only the learned finder separates them

# sha256 prefix -> cards that should be found
EXPECTED = {
    "649136e84793ef4e": 1,  # one card, grey table, rotated 90°
    "0ed40a34f59b0120": 1,
    "4cd04c7a192ca3f1": 1,
    "df6bf25b506a58ae": 1,
    "ae0b6d823b24f1d4": 1,
    "3bd71380781f9ffc": 8,  # 2 x 4 cards on a dark desk, bottom rows almost touching
    "1909f2b9cd21963a": 10,  # 10 cards packed edge to edge on a scan + cut-off strips (learned finder)
    "3f5c93ffa1c433cd": 1,  # low contrast, uneven light
    "c2cffddc8c41ea01": 1,
    "8726b1b923cd9149": 1,
}


def _local_files():
    up = ROOT / "data" / "uploads"
    found = {}
    if up.exists():
        for p in up.iterdir():
            h = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
            if h in EXPECTED:
                found[h] = p
    return found


FILES = _local_files()


@pytest.mark.skipif(not FILES, reason="the office's own photos are not on this machine")
@pytest.mark.parametrize("sha", sorted(EXPECTED))
def test_detect_count(sha):
    if sha not in FILES:
        pytest.skip("photo not present")
    if sha in NEEDS_MODEL and not cardnet.available():
        pytest.skip("needs the trained model file")
    p = FILES[sha]
    page = ingest.load_pages(p.read_bytes(), p.name)[0]
    quads = detect.detect_quads(page)
    assert len(quads) == EXPECTED[sha]
    for q in quads:  # every box is card shaped
        w = ((q[1] - q[0]) ** 2).sum() ** 0.5
        h = ((q[3] - q[0]) ** 2).sum() ** 0.5
        assert 1.25 <= max(w, h) / min(w, h) <= 2.2


# centres of the 10 whole cards on the packed scan (fractions of page width / height), checked by eye
PACKED_CENTRES = [(x, y) for y in (0.097, 0.290, 0.490, 0.692, 0.899) for x in (0.302, 0.767)]


@pytest.mark.skipif("1909f2b9cd21963a" not in FILES, reason="the packed scan is not on this machine")
def test_packed_scan_one_box_per_card():
    import cv2
    import numpy as np

    if not cardnet.available():
        pytest.skip("no trained model file")
    p = FILES["1909f2b9cd21963a"]
    page = ingest.load_pages(p.read_bytes(), p.name)[0]
    H, W = page.shape[:2]
    quads = detect.detect_quads(page)
    owners = []
    for cx, cy in PACKED_CENTRES:
        inside = [i for i, q in enumerate(quads)
                  if cv2.pointPolygonTest(np.float32(q).reshape(-1, 1, 2), (cx * W, cy * H), False) > 0]
        assert len(inside) == 1, (cx, cy, inside)
        owners.append(inside[0])
    assert len(set(owners)) == 10  # each card its own box
    for q in quads:  # boxes about one card big (a card is ~0.096 of this page)
        assert 0.07 < cv2.contourArea(np.float32(q)) / (H * W) < 0.13
