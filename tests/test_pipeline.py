"""End-to-end: synthetic scans -> card detection -> OCR -> parsed fields vs ground truth.

Runs once per OCR engine this machine has (Windows OCR on Windows, RapidOCR everywhere)."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from app import config, ingest, ocr  # noqa: E402
from app.normalize import phone_digits  # noqa: E402
from app.parser import parse_card  # noqa: E402
import make_samples  # noqa: E402

SAMPLES = ROOT / "tests" / "samples"

# file -> expected card names in reading order
FILES = {
    "card_a.png": ["card_a"],
    "card_e.png": ["card_e"],
    "card_d_new_job.jpg": ["card_d"],
    "scan_a4_four_cards.png": ["card_a", "card_b", "card_c", "card_e"],
    "scan_a4_four_cards.pdf": ["card_a", "card_b", "card_c", "card_e"],
    "scan_a4_no_border.jpg": ["card_a", "card_c"],
    "phone_photo_card_b.jpg": ["card_b"],
    "upside_down_card_c.png": ["card_c"],
    "card_f.png": ["card_f"],
    "card_g.png": ["card_g"],
    "card_h.png": ["card_h"],
}

# fields where an OCR misread of one glyph is tolerated (Kai-font names etc.)
FUZZY = {"name"}


def _engines() -> list[str]:
    found = []
    if sys.platform == "win32" and not ocr._windows_problem():
        found.append("windows")
    if importlib.util.find_spec("rapidocr") is not None:
        found.append("rapidocr")
    return found


@pytest.fixture(params=_engines())
def engine(request, monkeypatch):
    monkeypatch.setattr(config, "OCR_ENGINE", request.param)
    ocr.reset()
    yield request.param
    ocr.reset()


def setup_module():
    if not (SAMPLES / "card_a.png").exists():
        make_samples.main(SAMPLES)


def _similar(a: str, b: str) -> bool:
    if a == b:
        return True
    if len(a) != len(b) or len(a) < 3:
        return False
    return sum(x != y for x, y in zip(a, b)) <= 1


def check(parsed: dict, exp: dict) -> list[str]:
    errors = []
    for k, v in exp.items():
        if k == "phones":
            got = {phone_digits(p["number"]): p["kind"] for p in parsed["phones"]}
            for d, kind in v.items():
                if got.get(d) != kind:
                    errors.append(f"phone {d}/{kind} not in {got}")
        elif k == "emails":
            for e in v:
                if e not in parsed["emails"]:
                    errors.append(f"email {e} not in {parsed['emails']}")
        elif k.endswith("_contains"):
            field = k[: -len("_contains")]
            for frag in v:
                if frag not in parsed[field]:
                    errors.append(f"{field}: {frag!r} not in {parsed[field]!r}")
        else:
            ok = _similar(parsed[k], v) if k in FUZZY else parsed[k] == v
            if not ok:
                errors.append(f"{k}: got {parsed[k]!r}, want {v!r}")
    return errors


@pytest.mark.parametrize("filename", list(FILES))
def test_file(filename, engine):
    cards = ingest.process_bytes((SAMPLES / filename).read_bytes(), filename)
    expected = FILES[filename]
    assert len(cards) == len(expected), f"found {len(cards)} cards, want {len(expected)}"
    problems = []
    for card, name in zip(cards, expected):
        errs = check(parse_card(card.lines), make_samples.EXPECTED[name])
        problems += [f"{name}: {e}" for e in errs]
    assert not problems, "\n".join(problems)
