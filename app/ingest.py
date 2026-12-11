"""Turn an uploaded file (photo, scan, PDF) into oriented card images + OCR lines.

Pipeline per file:
  load pages (PDF pages rendered at 300 dpi; photos EXIF-rotated)
  -> find cards on each page (card outline detection, else content clustering, else whole page)
  -> perspective-correct and resize each card
  -> try 4 rotations, keep the one whose OCR text looks most like a business card
  -> OCR (ocr.py: Windows OCR zh-Hant-TW + en-US merged, or RapidOCR on a NAS / Linux)
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

import logging

from . import config, detect, ocr
from .normalize import is_cjk
from .parser import Line, SURNAMES_1, TITLE_KW_ZH, ZH_COMPANY_STRONG

try:  # iPhone HEIC photos
    import pillow_heif

    pillow_heif.register_heif_opener()
except Exception:  # pragma: no cover
    pass

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".heic", ".heif", ".gif"}
PDF_EXT = {".pdf"}
SUPPORTED_EXT = IMAGE_EXT | PDF_EXT
log = logging.getLogger("cards.ingest")
CARD_LONG_SIDE = 1300
MAX_PAGES = 300           # pages per PDF / TIFF
MAX_PAGE_SIDE = 5000      # px; a 300 dpi A4 is 3508
Image.MAX_IMAGE_PIXELS = 120_000_000  # refuse decompression bombs (~11000 x 11000)


@dataclass
class CardImage:
    image: np.ndarray            # BGR, oriented
    page: int
    index: int                   # card number on the page
    lines: list[Line] = field(default_factory=list)
    rotation: int = 0            # degrees applied (counter-clockwise)
    quad: list = field(default_factory=list)  # corners on the page, page pixels
    page_size: tuple = (0, 0)    # (width, height) of the page image


# ------------------------------------------------------------------ loading

def _pil_to_bgr(img: Image.Image) -> np.ndarray:
    img = ImageOps.exif_transpose(img)
    if img.mode not in ("RGB", "L"):
        bg = Image.new("RGB", img.size, (255, 255, 255))
        img = img.convert("RGBA")
        bg.paste(img, mask=img.split()[-1])
        img = bg
    arr = np.array(img.convert("RGB"))
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def _limit(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    f = MAX_PAGE_SIDE / max(h, w)
    return cv2.resize(img, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA) if f < 1 else img


def iter_pages(data: bytes, filename: str):
    """Yield pages one at a time (a 100-page scan never sits in memory at once)."""
    ext = Path(filename).suffix.lower()
    if ext in PDF_EXT or data[:5] == b"%PDF-":
        import pymupdf as fitz

        with fitz.open(stream=data, filetype="pdf") as doc:
            if doc.page_count > MAX_PAGES:
                raise ValueError(f"PDF 有 {doc.page_count} 頁，超過上限 {MAX_PAGES} 頁，請分成幾個檔案")
            for page in doc:
                dpi = min(300, MAX_PAGE_SIDE * 72 / max(page.rect.width, page.rect.height, 1))
                pix = page.get_pixmap(dpi=int(dpi), colorspace=fitz.csRGB, alpha=False)
                arr = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)
                yield cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        return
    with Image.open(io.BytesIO(data)) as img:
        n = getattr(img, "n_frames", 1)
        if n > MAX_PAGES:
            raise ValueError(f"圖檔有 {n} 頁，超過上限 {MAX_PAGES} 頁")
        for i in range(n):  # multi-page TIFF from some scanners
            img.seek(i)
            yield _limit(_pil_to_bgr(img.copy()))


def load_pages(data: bytes, filename: str) -> list[np.ndarray]:
    return list(iter_pages(data, filename))


def imwrite(path: Path, img: np.ndarray, quality: int = 88) -> None:
    """cv2.imwrite cannot handle non-ASCII Windows paths; encode in memory instead."""
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("jpeg encode failed")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(buf.tobytes())


# ------------------------------------------------------------ card detection

def _order(pts: np.ndarray) -> np.ndarray:
    pts = pts.reshape(4, 2).astype(np.float32)
    s = pts.sum(1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]], np.float32)


def _warp(img: np.ndarray, quad: np.ndarray) -> np.ndarray:
    tl, tr, br, bl = _order(quad)
    w = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    h = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    M = cv2.getPerspectiveTransform(np.array([tl, tr, br, bl]), dst)
    out = cv2.warpPerspective(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    m = max(2, int(0.008 * min(w, h)))  # trim the scanned edge line
    return out[m:h - m, m:w - m]


def _content_blobs(small: np.ndarray) -> list[tuple[int, int, int, int]]:
    H, W = small.shape[:2]
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 15)
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    k = max(9, int(0.03 * max(H, W)))
    grown = cv2.dilate(ink, np.ones((k, k), np.uint8))
    cnts, _ = cv2.findContours(grown, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = [cv2.boundingRect(c) for c in cnts]
    return [b for b in boxes if b[2] * b[3] >= 0.015 * H * W]


def _box_quad(x0, y0, x1, y1) -> np.ndarray:
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)


def find_cards(img: np.ndarray, split: bool = True) -> list[tuple[np.ndarray, np.ndarray]]:
    """Card crops found on a page/photo, each with its corner quad in page pixels.
    The whole image comes back as one card when nothing card-like is found."""
    H, W = img.shape[:2]
    whole = [(img, _box_quad(0, 0, W - 1, H - 1))]
    if not split:
        return whole
    quads = detect.detect_quads(img)
    if quads:
        return [(_warp(img, q), q) for q in quads]
    # flatbed scan without visible card edges: cluster the printed content.
    # Only for white scanner pages; on a phone photo this would cut one card into pieces.
    if not detect.is_scanner_page(img):
        return whole
    s = min(1.0, 1200 / max(H, W))
    small = cv2.resize(img, (int(W * s), int(H * s)), interpolation=cv2.INTER_AREA) if s < 1 else img
    sh, sw = small.shape[:2]
    boxes = []
    for x, y, w, h in sorted(_content_blobs(small), key=lambda b: (round(b[1] / (0.25 * sh)), b[0])):
        if not (1.0 <= max(w, h) / max(1, min(w, h)) <= 3.2):
            continue
        pad = int(0.06 * max(w, h))
        boxes.append((max(0, x - pad) / s, max(0, y - pad) / s, min(sw, x + w + pad) / s, min(sh, y + h + pad) / s))
    if not boxes:
        return whole
    return [(img[int(y0):int(y1), int(x0):int(x1)], _box_quad(x0, y0, x1, y1)) for x0, y0, x1, y1 in boxes]


def crop_quads(img: np.ndarray, quads: list) -> list[tuple[np.ndarray, np.ndarray]]:
    """Cards from boxes a person drew (review screen > 重新切割)."""
    return [(_warp(img, np.asarray(q, np.float32)), np.asarray(q, np.float32)) for q in quads]


def resize_card(card: np.ndarray, long_side: int = CARD_LONG_SIDE) -> np.ndarray:
    h, w = card.shape[:2]
    f = long_side / max(h, w)
    if 0.9 < f < 1.1:
        return card
    return cv2.resize(card, (int(w * f), int(h * f)), interpolation=cv2.INTER_CUBIC if f > 1 else cv2.INTER_AREA)


# --------------------------------------------------------------- orientation

_SIGNAL = re.compile(
    r"@|www\.|\.com|\.tw|0\d{1,3}[-\s)]\d{3,4}|09\d{2}|tel|fax|mobile|e-?mail|co\.|ltd|inc|corp|"
    r"manager|director|engineer|sales|taiwan|road|rd\.|sec\.|no\.",
    re.I,
)
_CJK_SIGNAL = list(ZH_COMPANY_STRONG) + TITLE_KW_ZH + list("市區路街號樓電話傳真手機地址")


def orientation_score(lines: list[Line]) -> float:
    text = "\n".join(l.text for l in lines)
    good = sum(1 for c in text if c.isascii() and c.isalnum() or is_cjk(c))
    junk = sum(1 for c in text if not (c.isascii() or is_cjk(c) or c.isspace()))
    hits = len(_SIGNAL.findall(text)) + sum(text.count(k) for k in _CJK_SIGNAL)
    hits += sum(1 for l in lines if l.text[:1] in SURNAMES_1 and 2 <= len(l.text.strip()) <= 4)
    return good * 0.2 - junk * 0.5 + hits * 4


def orient(card: np.ndarray) -> tuple[np.ndarray, int, float, list[Line]]:
    """Best rotation of the card: (image, degrees, score, the lines read at that rotation)."""
    best = (float("-inf"), card, 0, [])
    for k in range(4):
        img = np.ascontiguousarray(np.rot90(card, k)) if k else card
        lines = ocr.recognize(img, config.OCR_PRIMARY, None)
        sc = orientation_score(lines)
        if sc > best[0]:
            best = (sc, img, 90 * k, lines)
        if k == 0 and sc >= 60:  # clearly upright, skip the other rotations
            break
    return best[1], best[2], best[0], best[3]


# Windows OCR is erratic at some scales: a line can come back as radical fragments
# (業務部 -> 丵矛咅阝) or partially. Read the card at three sizes and, line by line,
# keep the reading that scores best. The sizes come from ocr.alt_long_sides()
# (none for RapidOCR, which reads the same at every size).
RARE = set(
    "阝纟巠咅丵礻殳亻氵扌忄犭钅讠饣冫冖宀廾彡彳艹辶刂卩尢屮巛幺廴弋彐攵毋氺爫牜疒癶禸罒耒虍衤"
    "覀豸釒飠訁糹丬亠勹匚厶夂夊龴丷乚亅冂凵匸卜丨丶丿乛"
)


def line_score(t: str) -> float:
    valid = sum(1 for c in t if (is_cjk(c) and c not in RARE) or (c.isascii() and c.isalnum()))
    rare = sum(1 for c in t if c in RARE)
    junk = sum(1 for c in t if not (c.isascii() or is_cjk(c) or c.isspace() or c in "：，。、（）"))
    return valid - 4 * rare - 2 * junk


def _box_overlap(a: Line, b: Line) -> float:
    ix = max(0.0, min(a.x + a.w, b.x + b.w) - max(a.x, b.x))
    iy = max(0.0, min(a.y + a.h, b.y + b.h) - max(a.y, b.y))
    small = min(a.w * a.h, b.w * b.h)
    return ix * iy / small if small > 0 else 0.0


def ensemble(base: list[Line], alternatives: list[list[Line]]) -> list[Line]:
    result = list(base)
    for alt in alternatives:
        for al in alt:
            ov = [i for i, bl in enumerate(result) if _box_overlap(bl, al) >= 0.5]
            s = line_score(al.text)
            if not ov:
                if s >= 3 and not any(c in RARE for c in al.text):
                    result.append(al)
                continue
            if s > sum(line_score(result[i].text) for i in ov) + 1:
                result = [l for i, l in enumerate(result) if i not in ov] + [al]
    return ocr.reading_order(result)


def read_card(card: np.ndarray, base: list[Line] | None = None) -> list[Line]:
    """OCR lines of an oriented card. ``base``: a full reading of this exact image, if one exists."""
    langs = (config.OCR_PRIMARY, config.OCR_SECONDARY or None)
    if base is None:
        base = ocr.recognize(card, *langs)
    alts = []
    for side in ocr.alt_long_sides():
        alt = resize_card(card, side)
        f = card.shape[1] / alt.shape[1]  # boxes back into the stored image's pixels
        alts.append([Line(l.text, l.x * f, l.y * f, l.w * f, l.h * f) for l in ocr.recognize(alt, *langs)])
    lines = ensemble(base, alts)
    try:
        return japanese_reading(card, lines) or lines
    except Exception:  # RapidOCR failing must not lose a card Windows OCR has read
        log.exception("RapidOCR re-read of a Japanese-looking card failed")
        return lines


# Windows OCR (zh-Hant-TW + en-US) cannot read Japanese kana: ソニー comes back as "Y 二", 〒 as 亍,
# ビル as 匕b. RapidOCR reads Chinese, English and Japanese with one model, so a card that looks
# Japanese is read again with it, and that reading is kept when it really has kana in it.
# A prefecture + city (神奈川県藤沢市, 東京都港区). 県 is Japanese only (Chinese writes 縣 / 县);
# 都 / 道 / 府 only as 東京都 / 北海道 / 大阪府 / 京都府 (Chinese: 成都市, 國道, 府前路).
JA_PREF = r"(?:東京都|北海道|大阪府|京都府|\S{1,3}県)[^\n]{1,8}?[市区町村郡]"
JA_HINT = re.compile(r"[〒亍]\s*\d|株式|会社|営業|取締役|携帯|丁目|番地|" + JA_PREF)
JA_GARBLE = set("亍匕歹夕卜冫亻丿厶") | RARE
JA_MIN_KANA = 3
# Japanese without kana: 株式会社丸久 / 山口県防府市大字江泊1936番地 / 代表取締役
JA_WORDS = re.compile(r"株式会社|有限会社|合同会社|取締役|" + JA_PREF)


def kana_count(text: str) -> int:
    """Kana in ``text``; ー and ・ do not count (OCR reads a dash as ー on Chinese cards too)."""
    return sum(1 for c in text if 0x3040 <= ord(c) <= 0x30FF and c not in "ー・")


def looks_japanese(text: str) -> bool:
    return kana_count(text) >= 2 or bool(JA_HINT.search(text)) or sum(c in JA_GARBLE for c in text) >= 3 \
        or sum(0x3100 <= ord(c) <= 0x312F for c in text) >= 2  # bopomofo: kana read as Chinese


def japanese_reading(card: np.ndarray, lines: list[Line]) -> list[Line] | None:
    """The RapidOCR reading of a Japanese card read by Windows OCR; None to keep ``lines``."""
    if ocr.engine() != "windows" or not looks_japanese("\n".join(l.text for l in lines)):
        return None
    alt = ocr.recognize_rapid(card)
    if not alt:
        return None
    text = "\n".join(l.text for l in alt)
    if kana_count(text) < JA_MIN_KANA and not JA_WORDS.search(text):
        return None
    if sum(len(l.text.strip()) <= 1 for l in alt) > len(alt) / 2:
        return None  # vertical text, read one character per line: neither engine reads it
    return alt


# ------------------------------------------------------------------- driver

def card_from_crop(crop: np.ndarray, quad, page_img: np.ndarray, page: int, index: int) -> CardImage:
    oriented, rot, _, lines = orient(resize_card(crop))
    # the orientation pass read one language only, except with an engine that reads all at once
    base = lines if ocr.reads_all_languages_at_once() else None
    return CardImage(image=oriented, page=page, index=index, lines=read_card(oriented, base), rotation=rot,
                     quad=np.asarray(quad).round(1).tolist(), page_size=(page_img.shape[1], page_img.shape[0]))


def iter_cards(data: bytes, filename: str, split: bool = True, skip=frozenset()):
    """Yield each card as soon as it is read, so callers can store it and free the memory.
    ``skip``: (page, index) pairs already stored by an interrupted run; they are not OCR'd again."""
    for p, page in enumerate(iter_pages(data, filename), start=1):
        for i, (crop, quad) in enumerate(find_cards(page, split=split), start=1):
            if (p, i) not in skip:
                yield card_from_crop(crop, quad, page, p, i)


def page_count(data: bytes, filename: str) -> int:
    if Path(filename).suffix.lower() in PDF_EXT or data[:5] == b"%PDF-":
        import pymupdf as fitz

        with fitz.open(stream=data, filetype="pdf") as doc:
            return doc.page_count
    with Image.open(io.BytesIO(data)) as img:
        return getattr(img, "n_frames", 1)


def page_image(data: bytes, filename: str, page: int) -> np.ndarray:
    for p, img in enumerate(iter_pages(data, filename), start=1):
        if p == page:
            return img
    raise KeyError(page)


def process_bytes(data: bytes, filename: str, split: bool = True) -> list[CardImage]:
    return list(iter_cards(data, filename, split))
