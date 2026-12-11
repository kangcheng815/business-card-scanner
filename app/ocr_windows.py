"""Windows built-in OCR (Windows.Media.Ocr) — free, offline, supports zh-Hant-TW / en-US / ja.

Language packs come from Windows Settings > Time & language > Language & region.

The zh-Hant-TW engine reads Chinese well but garbles Latin text (l->I, '.'->'/'),
while the en-US engine reads Latin well but drops Chinese. ``recognize`` runs both
and swaps each run of Latin words in a Chinese line for the en-US reading of the
same region, so labels such as 電話 / 傳真 survive next to clean numbers and emails.
"""
from __future__ import annotations

import asyncio
import threading
from dataclasses import dataclass

import cv2
import numpy as np

from .normalize import is_cjk
from .parser import Line, reading_order

_lock = threading.Lock()
# glyphs Windows OCR substitutes for common characters; the left side never appears in real cards
OCR_FIX = str.maketrans({"丵": "業"})
_engines: dict[str, object] = {}


@dataclass
class Word:
    text: str
    x: float
    y: float
    w: float
    h: float

    @property
    def cx(self):
        return self.x + self.w / 2

    @property
    def cy(self):
        return self.y + self.h / 2


def _engine(lang: str):
    from winrt.windows.globalization import Language
    from winrt.windows.media.ocr import OcrEngine

    if lang not in _engines:
        eng = OcrEngine.try_create_from_language(Language(lang))
        if eng is None:
            raise RuntimeError(f"Windows OCR language pack not installed: {lang}")
        _engines[lang] = eng
    return _engines[lang]


def available_languages() -> list[str]:
    from winrt.windows.media.ocr import OcrEngine

    return [l.language_tag for l in OcrEngine.available_recognizer_languages]


def _bitmap(img_bgr: np.ndarray):
    from winrt.windows.graphics.imaging import BitmapAlphaMode, BitmapPixelFormat, SoftwareBitmap
    from winrt.windows.storage.streams import DataWriter

    code = cv2.COLOR_BGR2BGRA if img_bgr.ndim == 3 else cv2.COLOR_GRAY2BGRA
    bgra = np.ascontiguousarray(cv2.cvtColor(img_bgr, code))
    h, w = bgra.shape[:2]
    writer = DataWriter()
    writer.write_bytes(bgra.tobytes())
    return SoftwareBitmap.create_copy_with_alpha_from_buffer(
        writer.detach_buffer(), BitmapPixelFormat.BGRA8, w, h, BitmapAlphaMode.PREMULTIPLIED
    )


async def _recognize(img_bgr: np.ndarray, lang: str):
    return await _engine(lang).recognize_async(_bitmap(img_bgr))


def ocr_words(img_bgr: np.ndarray, lang: str) -> list[list[Word]]:
    """Raw engine output: lines of words with pixel boxes."""
    with _lock:
        result = asyncio.run(_recognize(img_bgr, lang))
    out = []
    for ln in result.lines:
        words = []
        for wd in ln.words:
            r = wd.bounding_rect
            words.append(Word(wd.text, r.x, r.y, r.width, r.height))
        if words:
            out.append(words)
    return out


def line_from_words(words: list[Word]) -> Line:
    """Windows OCR returns one 'word' per CJK character; rebuild text, keeping real gaps as spaces."""
    words = sorted(words, key=lambda w: w.x)
    h = float(np.median([w.h for w in words]))
    text = ""
    for i, w in enumerate(words):
        if i:
            p = words[i - 1]
            gap = w.x - (p.x + p.w)
            both_latin = p.text[-1:].isascii() and w.text[:1].isascii()
            if both_latin or gap > 0.3 * h:
                text += " "
        text += w.text
    x0 = min(w.x for w in words)
    y0 = min(w.y for w in words)
    x1 = max(w.x + w.w for w in words)
    y1 = max(w.y + w.h for w in words)
    return Line(text=text.translate(OCR_FIX), x=x0, y=y0, w=x1 - x0, h=h)


HYPHEN_LIKE = set("一－—–·•‧」「”“’‘，、。")


def _latinish(t: str) -> bool:
    return bool(t) and not any(is_cjk(c) for c in t) and sum(c.isascii() for c in t) >= len(t) / 2


def _replaceable(t: str) -> bool:
    """A primary-engine word the Latin reading may replace: Latin text or stray punctuation."""
    return not any(is_cjk(c) for c in t) or all(c in HYPHEN_LIKE for c in t)


def _xoverlap(a: Word, b: Word) -> float:
    return max(0.0, min(a.x + a.w, b.x + b.w) - max(a.x, b.x))


def _overlap(a: Line, b: Line) -> float:
    ix = max(0.0, min(a.x + a.w, b.x + b.w) - max(a.x, b.x))
    iy = max(0.0, min(a.y + a.h, b.y + b.h) - max(a.y, b.y))
    small = min(a.w * a.h, b.w * b.h)
    return ix * iy / small if small > 0 else 0.0


def merge_engines(primary: list[list[Word]], latin: list[list[Word]]) -> list[Line]:
    flat = [(li, w) for li, line in enumerate(latin) for w in line]
    used: set[int] = set()
    lines: list[Line] = []
    for words in primary:
        latin_words = [w for w in words if _latinish(w.text)]
        if not latin_words or not flat:
            lines.append(line_from_words(words))
            continue
        y0 = min(w.y for w in words)
        y1 = max(w.y + w.h for w in words)
        hh = float(np.median([w.h for w in words]))
        chosen = [
            k for k, (_, ew) in enumerate(flat)
            if k not in used
            and y0 - 0.3 * hh <= ew.cy <= y1 + 0.3 * hh
            and _latinish(ew.text)
            and any(_xoverlap(ew, w) >= 0.4 * min(ew.w, w.w) for w in latin_words)
            # an English "word" spanning a Chinese character is the en engine misreading CJK
            # (55號1樓 -> "55?fi1tæ"); keep the Chinese engine's reading there
            and not any(not _replaceable(w.text) and ew.x < w.cx < ew.x + ew.w for w in words)
        ]
        used.update(chosen)
        en_ws = [flat[k][1] for k in chosen]
        def covered(w: Word) -> bool:
            # the engines split words differently ("345678" vs "345" "678"), so test both the
            # centre and how much of the word's width the Latin reading covers
            if any(ew.x - 0.15 * ew.h <= w.cx <= ew.x + ew.w + 0.15 * ew.h for ew in en_ws):
                return True
            return sum(_xoverlap(ew, w) for ew in en_ws) >= 0.5 * max(w.w, 1)

        keep = [w for w in words if not (_replaceable(w.text) and covered(w))]
        lines.append(line_from_words(keep + en_ws))
    # Latin lines the Chinese engine missed entirely
    for li, line in enumerate(latin):
        if any(k in used for k, (l2, _) in enumerate(flat) if l2 == li):
            continue
        ln = line_from_words(line)
        if len(ln.text) >= 4 and all(_overlap(ln, o) < 0.2 for o in lines):
            lines.append(ln)
    return reading_order(lines)


def recognize(img_bgr: np.ndarray, primary: str = "zh-Hant-TW", secondary: str | None = "en-US") -> list[Line]:
    zh = ocr_words(img_bgr, primary)
    en: list[list[Word]] = []
    if secondary:
        try:
            en = ocr_words(img_bgr, secondary)
        except RuntimeError:
            en = []
    return merge_engines(zh, en)
