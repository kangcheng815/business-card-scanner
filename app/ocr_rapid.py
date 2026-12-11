"""Cross-platform OCR: RapidOCR (PaddleOCR's PP-OCR models on onnxruntime).

Runs wherever Python runs — a NAS / Docker container / Linux / macOS / Windows — on the CPU,
offline: the model files ship inside the ``rapidocr`` pip package. One multilingual model
reads Traditional and Simplified Chinese, English and Japanese, so unlike Windows OCR there is
no second-language engine to merge.

``ingest.orient`` finds a card's rotation by reading it four ways and keeping the reading that
looks most like a business card. RapidOCR would defeat that by fixing the text itself, so:
  * the 180-degree line classifier is off (upside-down text stays unreadable), and
  * lines whose box is much taller than wide are dropped — that is text on its side, which the
    recogniser would otherwise read on its own — except a column of single stacked characters.
"""
from __future__ import annotations

import threading

import numpy as np

from .normalize import is_cjk
from .parser import Line, reading_order

_lock = threading.Lock()
_engine = None
VERTICAL = 1.5  # box height / width above this = a line on its side


def _get():
    global _engine
    if _engine is None:
        from rapidocr import RapidOCR

        _engine = RapidOCR(params={
            "Global.use_cls": False,
            "Global.return_word_box": True,
            "Global.log_level": "warning",
        })
    return _engine


def check() -> None:
    """Load the models now (raises when the package or its model files are missing)."""
    with _lock:
        _get()


def _items(words) -> list[tuple[str, float, float]]:
    """(text, left, right) per recognised word; CJK lines come back one character per item."""
    out = []
    for w in words or ():
        t = str(w[0])
        if not t.strip():
            continue
        xs = np.asarray(w[2], dtype=float).reshape(-1, 2)[:, 0]
        out.append((t, float(xs.min()), float(xs.max())))
    return out


def join_words(txt: str, words, h: float) -> str:
    """Line text with a space wherever the card shows a gap.

    The recogniser often drops spaces ("T:02-2345-6789#123F:02-2345-6780"), but in a line without
    Chinese it splits its word boxes at visible gaps, so those pieces get a space between them.
    A line with Chinese comes back one character per box, placed only roughly; there a space is
    added only for a wide gap, never inside a word (an address must not become "台北 市內 湖區")."""
    items = _items(words)
    if not items or "".join(t for t, _, _ in items) != txt.replace(" ", ""):
        return txt
    by_char = any(is_cjk(c) for c in txt)
    out, pos = "", 0
    for i, (t, x0, _) in enumerate(items):
        spaced = False
        while pos < len(txt) and txt[pos] == " ":
            spaced, pos = True, pos + 1
        if i and (spaced or not by_char or x0 - items[i - 1][2] > 0.6 * h):
            out += " "
        out += t
        pos += len(t)
    return out


def _vertical(txt: str, x: float, y: float, w: float, h: float) -> list[Line]:
    """A box much taller than wide. When it holds one CJK character per box-width of height it is a
    column of stacked characters — usually the first characters of letter-spaced labels
    (地　址 / 電　話 / 傳　真 read top to bottom as 地電傳) — so give each its own line.
    Anything else is text on its side and is dropped (see the module notes)."""
    chars = txt.replace(" ", "")
    n = len(chars)
    if n == 1:
        return [Line(text=chars, x=x, y=y, w=w, h=h)]
    if not all(is_cjk(c) for c in chars) or abs(h / n - w) > 0.45 * w:
        return []
    return [Line(text=c, x=x, y=y + i * h / n, w=w, h=h / n) for i, c in enumerate(chars)]


def _one_cjk(t: str) -> bool:
    return len(t) == 1 and is_cjk(t)


def join_spaced_chars(lines: list[Line]) -> list[Line]:
    """Rejoin letter-spaced Chinese that the detector cut apart: a lone character and the text
    beside it on the same printed line (地 + 址：台北市… -> 地址：台北市…, 王 + 小 + 明 -> 王小明).
    Only single characters are joined; two longer pieces on one row stay apart (a slogan next to
    an address is not one line)."""
    out: list[Line] = []
    for ln in sorted(lines, key=lambda l: l.x):
        for i, a in enumerate(out):
            small, big = sorted((a.h, ln.h))
            if not ((_one_cjk(a.text) and is_cjk(ln.text[0])) or (_one_cjk(ln.text) and is_cjk(a.text[-1]))):
                continue
            if (big <= 1.5 * small
                    and abs((a.y + a.h / 2) - (ln.y + ln.h / 2)) < 0.35 * small
                    and -0.3 * small < ln.x - (a.x + a.w) < 3 * small):
                x1 = max(a.x + a.w, ln.x + ln.w)
                y0, y1 = min(a.y, ln.y), max(a.y + a.h, ln.y + ln.h)
                h = ln.h if len(ln.text) > len(a.text) else a.h  # font size of the longer piece
                out[i] = Line(text=a.text + ln.text, x=a.x, y=y0, w=x1 - a.x, h=h)
                break
        else:
            out.append(ln)
    return out


def recognize(img_bgr: np.ndarray) -> list[Line]:
    with _lock:
        res = _get()(np.ascontiguousarray(img_bgr))
    if res.boxes is None or res.txts is None:
        return []
    words = res.word_results if res.word_results else [()] * len(res.txts)
    lines = []
    for box, txt, wds in zip(res.boxes, res.txts, words):
        pts = np.asarray(box, dtype=float).reshape(-1, 2)
        x0, y0 = pts.min(0)
        x1, y1 = pts.max(0)
        x, y, w, h = float(x0), float(y0), float(x1 - x0), float(y1 - y0)
        txt = str(txt).strip()
        if not txt:
            continue
        if h > VERTICAL * w:
            lines += _vertical(txt, x, y, w, h)
        else:
            lines.append(Line(text=join_words(txt, wds, h), x=x, y=y, w=w, h=h))
    return reading_order(join_spaced_chars(lines))
