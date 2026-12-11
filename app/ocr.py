"""Which OCR engine reads the cards (setting ``ocr_engine``).

  windows   Windows built-in OCR (ocr_windows.py). Windows 10/11 with the zh-TW / en-US language packs.
  rapidocr  RapidOCR (ocr_rapid.py). Any OS — a NAS, Docker, Linux, macOS or Windows; offline, CPU only.
  auto      (default) Windows OCR when it works on this machine, otherwise RapidOCR.
            So the same folder keeps reading cards after it is copied to a NAS.
"""
from __future__ import annotations

import logging
import sys
import threading

import numpy as np

from . import config
from .parser import Line, reading_order  # noqa: F401  (ingest uses ocr.reading_order)

log = logging.getLogger("cards.ocr")
ENGINES = ("auto", "windows", "rapidocr")
LABELS = {"windows": "Windows 內建 OCR", "rapidocr": "RapidOCR（跨平台）"}
# extra card sizes read and merged line by line (see ingest.read_card): Windows OCR is erratic at
# some scales; RapidOCR reads the same at every size, so one pass is enough there
ALT_LONG_SIDES = {"windows": (1000, 1600), "rapidocr": ()}

_lock = threading.Lock()
_chosen: str | None = None
_problem = ""


def _windows_problem() -> str:
    if sys.platform != "win32":
        return "Windows OCR 只能在 Windows 上使用"
    try:
        from . import ocr_windows

        langs = ocr_windows.available_languages()
    except Exception as e:  # winrt missing or broken
        return f"Windows OCR 無法使用（{type(e).__name__}: {e}）"
    missing = [l for l in (config.OCR_PRIMARY, config.OCR_SECONDARY) if l and l not in langs]
    if missing:
        return ("這台電腦缺少 OCR 語言套件：" + "、".join(missing)
                + "。請到 Windows 設定 → 時間與語言 → 語言與地區 新增該語言（含「光學字元辨識」），再重新啟動。")
    return ""


def _rapid_problem() -> str:
    try:
        from . import ocr_rapid

        ocr_rapid.check()
    except Exception as e:  # package or model files missing
        return (f"RapidOCR 無法使用（{type(e).__name__}: {e}）。"
                "請重新安裝套件（Windows：刪掉 .venv\\installed*.ok 再執行 start.bat；NAS：重新建置 Docker 映像）。")
    return ""


def _resolve() -> tuple[str, str]:
    want = config.OCR_ENGINE
    if want == "windows":
        return "windows", _windows_problem()
    if want == "rapidocr":
        return "rapidocr", _rapid_problem()
    if want != "auto":
        return "rapidocr", f"設定 ocr_engine 只能是 {' / '.join(ENGINES)}（目前是 {want!r}）"
    why_not = _windows_problem()
    if not why_not:
        return "windows", ""
    if sys.platform == "win32":
        log.warning("Windows OCR not usable (%s); using RapidOCR", why_not)
    return "rapidocr", _rapid_problem()


def engine() -> str:
    """The engine in use; decided once, on first use."""
    global _chosen, _problem
    with _lock:
        if _chosen is None:
            _chosen, _problem = _resolve()
        return _chosen


def problem() -> str:
    """Empty when the engine works, else a message for the upload page."""
    engine()
    return _problem


def label() -> str:
    return LABELS.get(engine(), engine())


def alt_long_sides() -> tuple[int, ...]:
    return ALT_LONG_SIDES.get(engine(), ())


def reads_all_languages_at_once() -> bool:
    """True when ``recognize(img, primary, None)`` already gives the full reading."""
    return engine() == "rapidocr"


def recognize(img_bgr: np.ndarray, primary: str | None = None, secondary: str | None = None) -> list[Line]:
    """OCR lines in reading order. ``primary`` / ``secondary`` are Windows OCR language tags;
    RapidOCR reads every language with one model and ignores them."""
    name = engine()
    if _problem:
        raise RuntimeError(_problem)
    if name == "windows":
        from . import ocr_windows

        return ocr_windows.recognize(img_bgr, primary or config.OCR_PRIMARY, secondary)
    from . import ocr_rapid

    return ocr_rapid.recognize(img_bgr)


_rapid_ok: bool | None = None


def recognize_rapid(img_bgr: np.ndarray) -> list[Line] | None:
    """A RapidOCR reading whatever the engine in use, or None when RapidOCR is not installed.
    Windows OCR cannot read Japanese kana; ingest.read_card uses this for Japanese cards."""
    global _rapid_ok
    if _rapid_ok is None:
        _rapid_ok = not _rapid_problem()
        if not _rapid_ok:
            log.warning("RapidOCR not available; Japanese cards stay with Windows OCR")
    if not _rapid_ok:
        return None
    from . import ocr_rapid

    return ocr_rapid.recognize(img_bgr)


def reset() -> None:
    """Forget the choice (tests that switch engines)."""
    global _chosen, _problem, _rapid_ok
    with _lock:
        _chosen, _problem, _rapid_ok = None, "", None
