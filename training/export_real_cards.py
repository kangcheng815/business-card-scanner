"""Collect real card images for the synthetic training pages (run with the app's .venv).

    .venv\\Scripts\\python.exe training\\export_real_cards.py [--hold-out SHA_PREFIX ...]

Cuts every card the current detector finds in data/uploads and saves it to
training/work/real_cards/. Pages that are kept apart for checking the trained model
(the packed scan) are skipped, so the model is never checked on cards it was trained on.
Everything stays on this computer; training/work/ is not part of the program.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from app import config, detect, ingest  # noqa: E402

OUT = ROOT / "training" / "work" / "real_cards"
HOLD_OUT = ("1909f2b9cd21963a",)  # packed no-gap scan: used only to check the model
# the same physical card also lies on the held-out page (MedGREEN): leave it out as well
SKIP = ("3bd71380781f_p1_8",)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hold-out", nargs="*", default=list(HOLD_OUT))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    seen, n = set(), 0
    for f in sorted(config.UPLOAD_DIR.iterdir()):
        if f.suffix.lower() not in ingest.SUPPORTED_EXT:
            continue
        data = f.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        if sha in seen or any(sha.startswith(h) for h in args.hold_out):
            continue
        seen.add(sha)
        for p, page in enumerate(ingest.load_pages(data, f.name), 1):
            for k, q in enumerate(detect.detect_quads(page), 1):
                crop = ingest._warp(page, q)
                h, w = crop.shape[:2]
                if min(h, w) < 120:
                    continue
                m = int(0.015 * min(h, w))  # stay inside the card edge
                crop = crop[m:h - m, m:w - m]
                s = 640 / max(crop.shape[:2])
                crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                name = f"{sha[:12]}_p{p}_{k}"
                if name in SKIP:
                    continue
                cv2.imencode(".png", crop)[1].tofile(str(OUT / f"{name}.png"))
                n += 1
    print(f"{n} real card images in {OUT}")


if __name__ == "__main__":
    main()
