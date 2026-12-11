"""Text normalisation shared by the parser, the database index and search queries."""
from __future__ import annotations

import re
import unicodedata

_WS = re.compile(r"\s+")


def nfkc(s: str | None) -> str:
    """Full-width -> half-width, compatibility forms folded (ＡＢＣ１２３ -> ABC123)."""
    return unicodedata.normalize("NFKC", s or "")


def clean_line(s: str | None) -> str:
    s = nfkc(s).replace("　", " ")
    return _WS.sub(" ", s).strip()


def search_norm(s: str | None) -> str:
    """Normalisation applied to both the indexed text and the user's query."""
    return _WS.sub(" ", nfkc(s).lower()).strip()


def is_cjk(ch: str) -> bool:
    o = ord(ch)
    return (
        0x4E00 <= o <= 0x9FFF
        or 0x3400 <= o <= 0x4DBF
        or 0xF900 <= o <= 0xFAFF
        or 0x20000 <= o <= 0x2A6DF
        or 0x3040 <= o <= 0x30FF  # kana (Japanese cards)
    )


def cjk_ratio(s: str) -> float:
    chars = [c for c in s if not c.isspace()]
    if not chars:
        return 0.0
    return sum(is_cjk(c) for c in chars) / len(chars)


def ascii_ratio(s: str) -> float:
    chars = [c for c in s if not c.isspace()]
    if not chars:
        return 0.0
    return sum(ord(c) < 128 for c in chars) / len(chars)


_EXT_SPLIT = re.compile(r"(?:分機|轉|ext\.?|ex\.?|x|#)", re.I)


def phone_digits(s: str | None) -> str:
    """Canonical digits used for matching and searching.

    '+886-2-2345-6789 #12' -> '0223456789'; '+886 (0)912 345 678' -> '0912345678'.
    Non-Taiwan international numbers keep their country code digits.
    """
    s = nfkc(s)
    s = _EXT_SPLIT.split(s, maxsplit=1)[0]
    d = re.sub(r"\D", "", s)
    if d.startswith("886") and len(d) >= 11:
        rest = d[3:]
        if rest.startswith("0"):
            rest = rest[1:]
        d = "0" + rest
    return d


def looks_like_phone_query(q: str) -> bool:
    q = nfkc(q).strip()
    if not q:
        return False
    digits = sum(c.isdigit() for c in q)
    return digits >= 4 and all(c.isdigit() or c in " -+().#" for c in q)
