"""Check the trained card finder on real pages (run with the app's .venv).

    .venv\\Scripts\\python.exe training\\evaluate.py [out_dir]

* the held-out packed scan: how many of its 10 whole cards are found, one box each
* every other upload: the model's boxes next to the classic detector's (count, overlap)
* the synthetic test pages in tests/samples
Writes overlay pictures (final choice = green, classic only = red) to out_dir for a visual check.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from app import cardnet, config, detect, ingest  # noqa: E402

# centres of the 10 whole cards on the packed scan (fractions of page width / height)
PACKED = "1909f2b9cd21963a"
PACKED_CENTRES = [(x, y) for y in (0.097, 0.290, 0.490, 0.692, 0.899) for x in (0.302, 0.767)]


def iou(a, b) -> float:
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    inter, _ = cv2.intersectConvexConvex(a, b)
    union = cv2.contourArea(a) + cv2.contourArea(b) - inter
    return float(inter / union) if union > 0 else 0.0


def overlay(img, model_q, classic_q, path):
    s = 900 / max(img.shape[:2])
    vis = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    for q in classic_q:
        cv2.polylines(vis, [np.round(np.asarray(q) * s).astype(np.int32)], True, (0, 0, 255), 3)
    for q in model_q:
        cv2.polylines(vis, [np.round(np.asarray(q) * s).astype(np.int32)], True, (0, 200, 0), 2)
    cv2.imencode(".jpg", vis)[1].tofile(str(path))


def match_centres(quads, centres, w, h):
    hit = 0
    used = set()
    for cx, cy in centres:
        p = (cx * w, cy * h)
        for i, q in enumerate(quads):
            if i not in used and cv2.pointPolygonTest(np.asarray(q, np.float32).reshape(-1, 1, 2), p, False) > 0:
                used.add(i)
                hit += 1
                break
    return hit


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "training" / "work" / "eval"
    out.mkdir(parents=True, exist_ok=True)
    print(f"model: {cardnet.MODEL_PATH} ({cardnet.MODEL_PATH.stat().st_size / 1e6:.1f} MB)")
    seen = set()
    for f in sorted(config.UPLOAD_DIR.iterdir()):
        if f.suffix.lower() not in ingest.SUPPORTED_EXT:
            continue
        data = f.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        if sha in seen:
            continue
        seen.add(sha)
        for p, page in enumerate(ingest.load_pages(data, f.name), 1):
            h, w = page.shape[:2]
            m = [q for q, _ in cardnet.detect(page)]
            c = detect.detect_quads(page, use_model=False)
            dbg = []
            final = detect.detect_quads(page, debug=dbg)
            pairs = [max((iou(a, b) for b in c), default=0) for a in m]
            line = f"{sha[:16]} p{p}: model {len(m)} classic {len(c)} -> {dbg[-1][1]} {len(final)}" \
                   f"  IoU(model->classic) " + " ".join(f"{x:.2f}" for x in pairs)
            if sha.startswith(PACKED):
                hit = match_centres(final, PACKED_CENTRES, w, h)
                line += f"  | packed: {hit}/10 cards hit, {len(final)} boxes"
            print(line)
            overlay(page, final, c, out / f"{sha[:12]}_p{p}.jpg")
    samples = ROOT / "tests" / "samples"
    for name in ("scan_a4_four_cards.png", "scan_a4_no_border.jpg", "phone_photo_card_b.jpg", "card_a.png",
                 "upside_down_card_c.png", "card_d_new_job.jpg"):
        f = samples / name
        if not f.exists():
            continue
        page = ingest.load_pages(f.read_bytes(), f.name)[0]
        m = [q for q, _ in cardnet.detect(page)]
        c = detect.detect_quads(page, use_model=False)
        dbg = []
        final = detect.detect_quads(page, debug=dbg)
        pairs = [max((iou(a, b) for b in c), default=0) for a in m]
        print(f"{name}: model {len(m)} classic {len(c)} -> {dbg[-1][1]} {len(final)}  IoU "
              + " ".join(f"{x:.2f}" for x in pairs))
        overlay(page, final, c, out / f"sample_{f.stem}.jpg")
    print("overlays in", out)


if __name__ == "__main__":
    main()
