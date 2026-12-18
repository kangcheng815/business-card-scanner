"""Settings. Override with environment variables or settings.json in the project root."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path, PurePosixPath, PureWindowsPath

ROOT = Path(__file__).resolve().parents[1]
_file = ROOT / "settings.json"
_cfg = json.loads(_file.read_text(encoding="utf-8-sig")) if _file.exists() else {}  # Notepad may add a BOM


def _get(key: str, default):
    return os.environ.get(f"CARDS_{key.upper()}", _cfg.get(key, default))


def _dir(value) -> Path:
    p = Path(value)
    return p if p.is_absolute() else ROOT / p  # relative to this folder, wherever it is started from


DATA_DIR = _dir(_get("data_dir", "data"))
# Point the printer's "scan to folder" (or a OneDrive / phone-sync folder) here.
INBOX_DIR = _dir(_get("inbox_dir", DATA_DIR / "inbox"))
# how people should find the inbox, if not by INBOX_DIR (in Docker that is a path inside the
# container; set this to the NAS share, e.g. \\NAS\名片掃描)
INBOX_DISPLAY = str(_get("inbox_display", ""))
HOST = str(_get("host", "0.0.0.0"))
PORT = int(_get("port", 8000))
PUBLIC_URL = str(_get("public_url", ""))
# auto: Windows OCR when it works on this machine, otherwise RapidOCR (NAS / Docker / Linux). See ocr.py.
OCR_ENGINE = str(_get("ocr_engine", "auto")).strip().lower()
OCR_PRIMARY = str(_get("ocr_primary", "zh-Hant-TW"))
OCR_SECONDARY = str(_get("ocr_secondary", "en-US"))
INBOX_POLL_SECONDS = float(_get("inbox_poll_seconds", 5))

DB_PATH = DATA_DIR / "cards.sqlite3"
UPLOAD_DIR = DATA_DIR / "uploads"
CARD_DIR = DATA_DIR / "cards"
PROCESSED_DIR = INBOX_DIR / "_已處理"


def ensure_dirs() -> None:
    for d in (DATA_DIR, INBOX_DIR, UPLOAD_DIR, CARD_DIR, PROCESSED_DIR):
        d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------- file paths kept in the database
# Card images and uploaded files are recorded relative to DATA_DIR ("cards/12.jpg"), so the data
# folder keeps working after it is copied elsewhere — another folder, another PC, or a NAS.
# Versions before that stored absolute Windows paths; data_file() still finds those files.
_FOLDERS = ("cards", "uploads")


def _parse(stored: str):
    if "\\" in stored or re.match(r"^[A-Za-z]:", stored):
        return PureWindowsPath(stored)
    return PurePosixPath(stored)


def stored_path(path: Path) -> str:
    """How a file under DATA_DIR is written in the database."""
    try:
        return Path(path).resolve().relative_to(DATA_DIR.resolve()).as_posix()
    except ValueError:
        return str(path)


def portable(stored: str) -> str:
    r"""An old absolute path (C:\...\data\cards\12.jpg) as the relative form ("cards/12.jpg")."""
    p = _parse(stored)
    if stored and (p.is_absolute() or p.drive) and len(p.parts) >= 2 and p.parts[-2] in _FOLDERS:
        return f"{p.parts[-2]}/{p.parts[-1]}"
    return stored


def data_file(stored: str) -> Path | None:
    """The file a database path refers to (None when no file was recorded)."""
    if not stored:
        return None
    p = _parse(stored)
    if not (p.is_absolute() or p.drive):
        return DATA_DIR.joinpath(*p.parts)
    native = Path(stored)
    if native.is_absolute() and native.exists():
        return native
    rel = portable(stored)
    return DATA_DIR.joinpath(*rel.split("/")) if rel != stored else native
