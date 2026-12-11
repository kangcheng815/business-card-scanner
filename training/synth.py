"""Synthetic pages for training the card segmenter.

A page is composed from a bank of card images (cards rendered here with random text, logos and
colours, plus crops of real cards from training/work/real_cards) laid out the ways people scan:

  packed   flatbed scan, cards pushed together edge to edge (sometimes running off the page)
  gapped   flatbed scan, cards with gaps, slightly rotated
  desk     phone photo: several cards on a table / desk / mat, drop shadows, perspective
  single   phone photo of one card filling much of the frame, sometimes with a sticker or tag

What separates touching cards on a real scan is faint: a thin shadow line, a change of paper
colour, where the printing stops, the regular card size. All of these are imitated.

Labels per pixel: ``mask`` (any card) and ``core`` (the card shrunk by 12 % of its short side),
so cores of cards that touch stay apart and can be counted.
"""
from __future__ import annotations

import math
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "training" / "work"
PAGE = 1024           # long side of a page at training / inference scale
CORE = 0.12           # core = card shrunk by this fraction of its short side

FONT_DIR = Path("C:/Windows/Fonts")
ZH_FONTS = ["msjh.ttc", "msjhbd.ttc", "msjhl.ttc", "kaiu.ttf", "mingliu.ttc", "mingliub.ttc", "msyh.ttc",
            "msyhbd.ttc", "simsun.ttc", "NotoSansTC-VF.ttf"]
EN_FONTS = ["arial.ttf", "arialbd.ttf", "ARIALN.TTF", "calibri.ttf", "calibrib.ttf", "georgia.ttf", "georgiab.ttf",
            "times.ttf", "timesbd.ttf", "verdana.ttf", "tahoma.ttf", "segoeui.ttf", "segoeuib.ttf", "consola.ttf",
            "impact.ttf", "segoeuil.ttf"]

ZH_CHARS = ("的一是在不了有和人這中大為上個國我以要他時來用們生到作地於出就分對成會可主發年動同工也能下過子說產種面"
            "而方後多定行學法所民得經十三之進著等部度家電力裡如水化高自二理起小物現實加量都兩體制機當使點從業本去把性"
            "好應開它合還因由其些然前外天政四日那社義事平形相全表間樣與關各重新線內數正心反你明看原又麼利比或但質氣第"
            "向道命此變條只沒結解問意建月公無系軍很情者最立代想已通並提直題黨程展五果料象員革位入常文總次品式活設及管"
            "特件長求老頭基資邊流路級少圖山統接知較將組見計別她手角期根論運農指幾九區強放決西被幹做必戰先回則任取據處"
            "府研質科技股份限司企劃專案經理董事業務協會醫院診所律師事務所建設實業國際貿易電子資訊工程顧問網路行銷市場"
            "台北新竹中南高雄桃園縣鄉鎮村里段巷弄號樓之室信義忠孝仁愛和平民生復興中山中正大安松山內湖士林")
SURNAMES = "陳林黃張李王吳劉蔡楊許鄭謝郭洪曾邱廖賴周徐蘇葉莊呂江何蕭羅高潘簡朱鍾游彭詹胡施沈余盧梁趙顏柯翁魏孫戴"
TITLES_ZH = ["總經理", "董事長", "經理", "副理", "業務經理", "專案經理", "工程師", "設計總監", "執行長", "協理", "特別助理",
             "業務專員", "主任", "科長", "律師", "醫師", "會計師", "營業專員", "資深經理", "技術長"]
TITLES_EN = ["General Manager", "President", "Sales Manager", "Project Manager", "Senior Engineer", "Director",
             "CEO", "Account Executive", "Marketing Specialist", "Chief Technology Officer", "Designer", "Consultant"]
FIRST_EN = ["David", "Emily", "Chris", "Henry", "Ian", "Mike", "Jasper", "Amy", "Grace", "Kevin", "Jason", "Linda",
            "Peter", "Tina", "Vincent", "Irene", "Eric", "Joyce", "Allen", "Cindy"]
LAST_EN = ["Chen", "Lin", "Huang", "Chang", "Lee", "Wang", "Wu", "Liu", "Tsai", "Yang", "Hsu", "Cheng", "Kuo", "Tseng"]
WORDS_EN = ["Technology", "Systems", "International", "Design", "Electronics", "Precision", "Digital", "Global",
            "Robotics", "Bio", "Green", "Energy", "Creative", "Logistics", "Medical", "Trading", "Network", "Cloud"]
STREETS = ["Zhongshan Rd.", "Xinyi Rd.", "Renai Rd.", "Minsheng E. Rd.", "Fuxing N. Rd.", "Daqing St.", "Gongyi Rd."]
CITIES = ["Taipei", "Taichung", "Hsinchu", "Kaohsiung", "Tainan", "Taoyuan", "New Taipei City"]

_font_cache: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}


def font(name: str, size: int) -> ImageFont.FreeTypeFont:
    key = (name, size)
    if key not in _font_cache:
        try:
            _font_cache[key] = ImageFont.truetype(str(FONT_DIR / name), size)
        except OSError:
            _font_cache[key] = ImageFont.truetype(str(FONT_DIR / "arial.ttf"), size)
    return _font_cache[key]


def zh(rng: random.Random, n: int) -> str:
    return "".join(rng.choice(ZH_CHARS) for _ in range(n))


def phone(rng: random.Random) -> str:
    style = rng.random()
    if style < 0.4:
        return f"0{rng.randint(2, 8)}-{rng.randint(2000, 2999)}-{rng.randint(1000, 9999)}"
    if style < 0.7:
        return f"09{rng.randint(10, 99)}-{rng.randint(100, 999)}-{rng.randint(100, 999)}"
    return f"+886-{rng.randint(2, 9)}-{rng.randint(2000, 8999)}-{rng.randint(1000, 9999)}"


def text_lines(rng: random.Random) -> list[tuple[str, str, float]]:
    """(kind, text, relative size) for one card."""
    name_zh = rng.choice(SURNAMES) + zh(rng, rng.choice((1, 2, 2)))
    first, last = rng.choice(FIRST_EN), rng.choice(LAST_EN)
    comp_zh = zh(rng, rng.randint(2, 6)) + rng.choice(["股份有限公司", "有限公司", "科技股份有限公司", "事務所", "協會", "診所", ""])
    comp_en = f"{rng.choice(WORDS_EN)} {rng.choice(WORDS_EN)} {rng.choice(['Co., Ltd.', 'Inc.', 'Corp.', 'Ltd.'])}"
    dom = rng.choice(WORDS_EN).lower() + rng.choice([".com.tw", ".com", ".tw", ".io"])
    out = []
    english = rng.random() < 0.25
    if not english:
        out.append(("company", comp_zh, rng.uniform(1.1, 1.6)))
    if rng.random() < 0.6 or english:
        out.append(("company2", comp_en, rng.uniform(0.7, 1.3)))
    if not english:
        out.append(("name", " ".join(name_zh) if rng.random() < 0.3 else name_zh, rng.uniform(1.6, 2.4)))
        out.append(("title", rng.choice(TITLES_ZH), rng.uniform(0.9, 1.2)))
    if rng.random() < 0.5 or english:
        out.append(("name2", f"{first} {last}", rng.uniform(0.9, 1.8)))
        out.append(("title2", rng.choice(TITLES_EN), rng.uniform(0.7, 1.0)))
    info = [f"{rng.choice(['T', 'Tel', '電話', 'TEL'])}: {phone(rng)}", f"{rng.choice(['M', 'Mobile', '手機'])}: {phone(rng)}",
            f"{rng.choice(['E', 'E-mail', 'Email'])}: {first.lower()}.{last.lower()}@{dom}",
            f"{rng.choice(['F', 'Fax', '傳真'])}: {phone(rng)}"]
    if english:
        info.append(f"{rng.randint(1, 300)}F., No. {rng.randint(1, 999)}, {rng.choice(STREETS)}, {rng.choice(CITIES)}")
    else:
        info.append(f"{rng.randint(100, 999)}{zh(rng, 2)}市{zh(rng, 2)}區{zh(rng, 2)}路{rng.randint(1, 300)}號{rng.randint(2, 20)}樓")
    info.append(f"www.{dom}")
    rng.shuffle(info)
    for t in info[: rng.randint(2, len(info))]:
        out.append(("info", t, rng.uniform(0.75, 0.95)))
    return out


def _light(rng):
    v = rng.randint(238, 255)
    return (v, v - rng.randint(0, 4), v - rng.randint(0, 8))


def _rand_color(rng, lo=0, hi=255):
    return tuple(rng.randint(lo, hi) for _ in range(3))


def render_card(rng: random.Random) -> np.ndarray:
    """One synthetic business card (BGR)."""
    W = 900
    H = int(W / rng.choice([1.65, 1.65, 1.75, 1.6, 1.5, 1.8]))
    r = rng.random()
    dark = False
    if r < 0.55:
        bg = _light(rng)
    elif r < 0.72:
        bg = tuple(rng.randint(215, 252) for _ in range(3))  # cream / pastel
    elif r < 0.82:
        bg = (rng.randint(15, 70), rng.randint(15, 70), rng.randint(15, 90))
        dark = True
    elif r < 0.92:
        bg = _rand_color(rng, 60, 230)
        dark = sum(bg) < 400
    else:
        g = rng.randint(200, 235)
        bg = (g, g, g)
    img = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(img)
    ink = (rng.randint(200, 255),) * 3 if dark else (rng.randint(0, 70), rng.randint(0, 70), rng.randint(0, 80))
    accent = _rand_color(rng, 0, 220)

    # decorations: colour band, corner shape, printed frame, gradient, texture
    if rng.random() < 0.35:
        side = rng.choice("lrtb")
        t = rng.uniform(0.04, 0.35)
        box = {"l": (0, 0, int(W * t), H), "r": (int(W * (1 - t)), 0, W, H),
               "t": (0, 0, W, int(H * t)), "b": (0, int(H * (1 - t)), W, H)}[side]
        d.rectangle(box, fill=accent)
    if rng.random() < 0.15:
        cx, cy = rng.choice([(0, 0), (W, 0), (0, H), (W, H)])
        rad = rng.randint(80, 300)
        d.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), fill=_rand_color(rng, 40, 240))
    if rng.random() < 0.10:
        m = rng.randint(12, 40)
        d.rectangle((m, m, W - m, H - m), outline=accent, width=rng.randint(2, 6))
    if rng.random() < 0.12:
        y0 = rng.randint(0, H)
        d.line((0, y0, W, y0 + rng.randint(-60, 60)), fill=accent, width=rng.randint(3, 18))
    arr = np.asarray(img).astype(np.float32)
    if rng.random() < 0.2:
        arr += np.random.default_rng(rng.randint(0, 2**31)).normal(0, rng.uniform(2, 7), arr.shape[:2])[..., None]
    if rng.random() < 0.15:
        gx = np.linspace(-1, 1, W)[None, :, None] * rng.uniform(-25, 25)
        arr += gx
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)

    back = rng.random() < 0.10   # card back: big logo / company only
    logo_box = None
    if back or rng.random() < 0.6:
        s = rng.randint(70, 150) if not back else rng.randint(150, 260)
        if back:
            x, y = (W - s) // 2, (H - s) // 2 - 30
        else:
            x, y = rng.choice([(40, 30), (W - s - 40, 30), (40, H - s - 30), (W - s - 40, H - s - 30)])
        kind = rng.random()
        col = _rand_color(rng, 0, 230)
        if kind < 0.35:
            d.ellipse((x, y, x + s, y + s), outline=col, width=rng.randint(4, 14))
        elif kind < 0.6:
            pts = [(x + s / 2 + s / 2 * math.cos(a), y + s / 2 + s / 2 * math.sin(a))
                   for a in np.linspace(0, 2 * math.pi, rng.randint(3, 7), endpoint=False) + rng.random()]
            d.polygon(pts, fill=col)
        elif kind < 0.8:
            d.rounded_rectangle((x, y, x + s, y + int(s * 0.6)), radius=s // 6, fill=col)
            d.text((x + 10, y + 5), zh(rng, 1) if rng.random() < 0.5 else rng.choice(WORDS_EN)[:3],
                   fill=bg, font=font(rng.choice(ZH_FONTS), int(s * 0.45)))
        else:
            d.text((x, y), rng.choice(WORDS_EN).upper()[:6], fill=col, font=font(rng.choice(EN_FONTS), int(s * 0.5)))
        logo_box = (x, y, x + s, y + s)
    if back:
        d.text((W // 2 - 200, H - 140), zh(rng, rng.randint(3, 8)), fill=ink, font=font(rng.choice(ZH_FONTS), 44))
    else:
        lines = text_lines(rng)
        base = rng.randint(24, 34)
        align = rng.choice(["left", "left", "right", "center", "split"])
        x0 = rng.randint(35, 90)
        y = rng.randint(30, 70)
        if logo_box and logo_box[1] < H / 2 and align in ("left", "split") and logo_box[0] < W / 2:
            x0 = logo_box[2] + 25
        zf, ef = rng.choice(ZH_FONTS), rng.choice(EN_FONTS)
        for i, (kind, t, rel) in enumerate(lines):
            size = int(base * rel)
            f = font(zf if any("\u4e00" <= c <= "\u9fff" for c in t) else ef, size)
            tw = d.textlength(t, font=f)
            if align == "right" or (align == "split" and i % 2):
                x = W - 50 - tw
            elif align == "center":
                x = (W - tw) / 2
            else:
                x = x0
            col = accent if kind.startswith("company") and rng.random() < 0.4 else ink
            if y + size > H - 20:
                break
            if rng.random() < 0.15 and kind == "info":
                d.ellipse((x - 34, y + 4, x - 12, y + 26), fill=accent)
            d.text((x, y), t, fill=col, font=f)
            y += int(size * rng.uniform(1.25, 1.7)) + (rng.randint(10, 40) if kind.startswith(("name", "title")) else 0)
        if rng.random() < 0.18:  # QR-code-like block
            q = rng.randint(110, 170)
            qx, qy = (W - q - 40, H - q - 30) if rng.random() < 0.7 else (W - q - 40, 30)
            cells = np.random.default_rng(rng.randint(0, 2**31)).random((21, 21)) < 0.5
            cs = q / 21
            for (i, j) in zip(*np.nonzero(cells)):
                d.rectangle((qx + j * cs, qy + i * cs, qx + (j + 1) * cs, qy + (i + 1) * cs), fill=(0, 0, 0))
    out = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
    if rng.random() < 0.12:
        out = np.ascontiguousarray(np.rot90(out, rng.choice([1, 3])))  # vertical card
    return out


# ------------------------------------------------------------------ backgrounds

def background(rng: random.Random, h: int, w: int, kind: str | None = None) -> np.ndarray:
    nrng = np.random.default_rng(rng.randint(0, 2**31))
    kind = kind or rng.choice(["solid", "solid", "dark", "wood", "wood", "speckle", "mat", "fabric", "gradient", "white"])
    if kind == "white":
        v = rng.randint(225, 255)
        img = np.full((h, w, 3), v, np.float32) + nrng.normal(0, 1.5, (h, w, 1))
    elif kind == "dark":
        img = np.full((h, w, 3), _rand_color(rng, 5, 60), np.float32) + nrng.normal(0, rng.uniform(2, 10), (h, w, 1))
    elif kind == "wood":
        base = np.array([rng.randint(40, 110), rng.randint(80, 150), rng.randint(130, 210)], np.float32)  # BGR brown
        ys = np.arange(h)[:, None]
        xs = np.arange(w)[None, :]
        horiz = rng.random() < 0.5
        u, v = (ys, xs) if horiz else (xs, ys)
        grain = np.sin(u / rng.uniform(3, 9) + 3 * np.sin(v / rng.uniform(40, 120)) + nrng.normal(0, 0.3, (h, w)))
        img = base[None, None, :] * (1 + 0.12 * grain[..., None]) + nrng.normal(0, 4, (h, w, 1))
        plank = rng.randint(50, 160)
        for p in range(0, (h if horiz else w), plank):
            off = p + rng.randint(-5, 5)
            if horiz:
                img[max(0, off - 2): off + 2] *= 0.45
            else:
                img[:, max(0, off - 2): off + 2] *= 0.45
    elif kind == "speckle":
        img = np.full((h, w, 3), rng.randint(5, 40), np.float32) + nrng.normal(0, 6, (h, w, 1))
        spots = nrng.random((h, w)) < rng.uniform(0.0005, 0.004)
        img[spots] = rng.randint(150, 255)
        img = cv2.GaussianBlur(img, (3, 3), 0)
    elif kind == "mat":
        img = np.full((h, w, 3), _rand_color(rng, 30, 140), np.float32)
        step = rng.randint(18, 45)
        line = np.array(_rand_color(rng, 120, 240), np.float32)
        img[::step] = line
        img[:, ::step] = line
        img += nrng.normal(0, 3, (h, w, 1))
    elif kind == "fabric":
        img = nrng.normal(0, 1, (h, w, 3)).astype(np.float32)
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(1, 4)) * rng.uniform(15, 40)
        img += np.array(_rand_color(rng, 40, 200), np.float32)
    elif kind == "gradient":
        a, b = np.array(_rand_color(rng, 20, 230), np.float32), np.array(_rand_color(rng, 20, 230), np.float32)
        t = np.linspace(0, 1, h)[:, None, None] if rng.random() < 0.5 else np.linspace(0, 1, w)[None, :, None]
        img = a * (1 - t) + b * t + np.zeros((h, w, 3), np.float32)
    else:
        img = np.full((h, w, 3), _rand_color(rng, 60, 220), np.float32) + nrng.normal(0, rng.uniform(1, 6), (h, w, 1))
    return img.astype(np.float32)


# ------------------------------------------------------------------ the card bank

SYNTH_DIR = WORK / "synth_cards"
REAL_DIR = WORK / "real_cards"


def _render_one(seed: int) -> None:
    im = render_card(random.Random(seed))
    s = 640 / max(im.shape[:2])
    im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    cv2.imencode(".png", im)[1].tofile(str(SYNTH_DIR / f"s{seed:05d}.png"))


def render_bank(n: int, workers: int = 8) -> None:
    """Pre-render ``n`` synthetic cards to training/work/synth_cards (pages load them on demand)."""
    from multiprocessing import Pool
    SYNTH_DIR.mkdir(parents=True, exist_ok=True)
    with Pool(workers) as pool:
        pool.map(_render_one, range(n), chunksize=16)


def _read(f: Path) -> np.ndarray:
    return cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_COLOR)


class Bank:
    """Card images to lay out: pre-rendered synthetic cards + real card crops (loaded on demand)."""

    def __init__(self, n_synth: int = 0, seed: int = 0, synth_dir: Path = SYNTH_DIR, real_dir: Path = REAL_DIR):
        self.synth_files = sorted(synth_dir.glob("*.png")) if synth_dir.exists() else []
        self.synth = [render_card(random.Random(seed + i)) for i in range(n_synth)] if not self.synth_files else []
        self.real = [im for im in (_read(f) for f in sorted(real_dir.glob("*.png"))) if im is not None] \
            if real_dir.exists() else []
        self._cache: dict[Path, np.ndarray] = {}

    def _synth(self, rng: random.Random) -> np.ndarray:
        if not self.synth_files:
            return rng.choice(self.synth)
        f = rng.choice(self.synth_files)
        im = self._cache.get(f)
        if im is None:
            im = _read(f)
            if len(self._cache) > 300:
                self._cache.pop(next(iter(self._cache)))
            self._cache[f] = im
        return im

    def card(self, rng: random.Random) -> np.ndarray:
        if self.real and rng.random() < 0.35:
            im = rng.choice(self.real).astype(np.float32)
            # colour / brightness jitter so the few real cards don't repeat exactly
            im = im * rng.uniform(0.85, 1.12) + rng.uniform(-18, 18)
            im += np.array([rng.uniform(-8, 8) for _ in range(3)], np.float32)
            im = np.clip(im, 0, 255).astype(np.uint8)
        else:
            im = self._synth(rng)
        k = rng.random()
        if k < 0.25:
            im = np.ascontiguousarray(im[::-1, ::-1])  # placed upside down
        elif k < 0.33:
            im = np.ascontiguousarray(np.rot90(im, rng.choice([1, 3])))
        return im


# ------------------------------------------------------------------ composing pages

def _paste(canvas: np.ndarray, card: np.ndarray, quad: np.ndarray) -> None:
    """Warp ``card`` onto ``quad`` (tl, tr, br, bl) of the float canvas."""
    h, w = card.shape[:2]
    src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    M = cv2.getPerspectiveTransform(src, quad.astype(np.float32))
    H, W = canvas.shape[:2]
    warped = cv2.warpPerspective(card.astype(np.float32), M, (W, H), flags=cv2.INTER_LINEAR)
    m = cv2.warpPerspective(np.ones((h, w), np.float32), M, (W, H), flags=cv2.INTER_LINEAR)[..., None]
    canvas[:] = canvas * (1 - m) + warped * m


def _rect_quad(cx, cy, w, h, ang_deg) -> np.ndarray:
    a = math.radians(ang_deg)
    c, s = math.cos(a), math.sin(a)
    pts = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]])
    return (pts @ np.array([[c, s], [-s, c]]) + [cx, cy]).astype(np.float32)


def _edge_shadow(canvas, quad, rng, strength, width, sides_p=0.7):
    """Thin dark line along card edges (the scanner lamp's shadow at a card edge)."""
    H, W = canvas.shape[:2]
    layer = np.zeros((H, W), np.float32)
    for i in range(4):
        if rng.random() > sides_p:
            continue
        a, b = quad[i], quad[(i + 1) % 4]
        cv2.line(layer, tuple(np.round(a).astype(int)), tuple(np.round(b).astype(int)),
                 rng.uniform(0.5, 1.0) * strength, width, cv2.LINE_AA)
    if layer.any():
        layer = cv2.GaussianBlur(layer, (0, 0), rng.uniform(0.6, 1.6))
        canvas -= layer[..., None]


def _drop_shadow(canvas, quad, rng):
    H, W = canvas.shape[:2]
    m = np.zeros((H, W), np.float32)
    off = np.array([rng.uniform(-6, 10), rng.uniform(-6, 12)], np.float32)
    cv2.fillPoly(m, [np.round(quad + off).astype(np.int32)], 1.0)
    m = cv2.GaussianBlur(m, (0, 0), rng.uniform(3, 12))
    canvas *= (1 - rng.uniform(0.25, 0.6) * m)[..., None]


def _card_size(rng, card, long_px):
    h, w = card.shape[:2]
    s = long_px / max(h, w)
    return w * s, h * s


def layout_packed(rng, bank):
    portrait = rng.random() < 0.75
    ar = rng.choice([1.414, 1.414, 1.3, 1.55])
    H, W = (PAGE, int(PAGE / ar)) if portrait else (int(PAGE / ar), PAGE)
    canvas = background(rng, H, W, "white")
    long_px = rng.uniform(230, 360)
    cw, ch = long_px, long_px / rng.choice([1.65, 1.65, 1.75, 1.6])
    gap = rng.choice([0, 0, 0, 1, 2, -1, -2, 3, 5])
    if rng.random() < 0.45:
        # one block of cards pushed together, the rest of the page blank paper (not a card!)
        cols = rng.randint(1, max(1, min(3, int((W - 10) // (cw + gap)))))
        rows = rng.randint(1, max(1, min(5, int((H - 10) // (ch + gap)))))
        x0 = rng.uniform(5, max(6, W - cols * (cw + gap) - 5))
        y0 = rng.uniform(5, max(6, H - rows * (ch + gap) - 5))
    else:  # the whole glass covered, cards running off the edges
        x0 = rng.uniform(-0.6 * cw, 0.25 * cw)
        y0 = rng.uniform(-0.3 * ch, 0.25 * ch)
        cols = int((W - x0) / (cw + gap)) + 1
        rows = int((H - y0) / (ch + gap)) + 1
    quads, cards = [], []
    shadow = rng.uniform(0, 45) if rng.random() < 0.7 else 0
    col_shift = [rng.uniform(-6, 6) if rng.random() < 0.5 else 0 for _ in range(cols)]
    order = [(r, c) for r in range(rows) for c in range(cols)]
    rng.shuffle(order)
    for r, c in order:
        if rng.random() < 0.08:
            continue  # an empty slot
        card = bank.card(rng)
        if card.shape[0] > card.shape[1]:
            card = np.ascontiguousarray(np.rot90(card))  # packed scans: keep cards the same way
        cx = x0 + c * (cw + gap) + cw / 2 + rng.uniform(-3, 3)
        cy = y0 + r * (ch + gap) + ch / 2 + rng.uniform(-3, 3) + col_shift[c]
        q = _rect_quad(cx, cy, cw * rng.uniform(0.98, 1.02), ch * rng.uniform(0.98, 1.02), rng.uniform(-1.2, 1.2))
        if q[:, 0].max() < 8 or q[:, 1].max() < 8 or q[:, 0].min() > W - 8 or q[:, 1].min() > H - 8:
            continue
        _paste(canvas, card, q)
        if shadow:
            _edge_shadow(canvas, q, rng, shadow, rng.choice([1, 1, 2, 3]))
        quads.append(q)
        cards.append(card)
    return canvas, quads, {"levels": rng.random() < 0.7}


def _place_free(rng, W, H, sizes, angle, gap, tries=60):
    quads, polys = [], []
    for (w, h) in sizes:
        for _ in range(tries):
            cx, cy = rng.uniform(w * 0.4, W - w * 0.4), rng.uniform(h * 0.4, H - h * 0.4)
            q = _rect_quad(cx, cy, w, h, rng.uniform(-angle, angle))
            if q[:, 0].min() < 2 or q[:, 1].min() < 2 or q[:, 0].max() > W - 3 or q[:, 1].max() > H - 3:
                continue
            grown = _rect_quad(cx, cy, w + 2 * gap, h + 2 * gap, 0)
            if any(cv2.intersectConvexConvex(grown, p)[0] > 0 for p in polys):
                continue
            quads.append(q)
            polys.append(cv2.convexHull(q).reshape(-1, 2).astype(np.float32))
            break
    return quads


def layout_gapped(rng, bank):
    portrait = rng.random() < 0.7
    H, W = (PAGE, int(PAGE / 1.414)) if portrait else (int(PAGE / 1.414), PAGE)
    canvas = background(rng, H, W, "white")
    n = rng.randint(1, 10)
    cards = [bank.card(rng) for _ in range(n)]
    long_px = rng.uniform(200, 360)
    sizes = [_card_size(rng, c, long_px) for c in cards]
    quads = _place_free(rng, W, H, sizes, rng.choice([1, 3, 8]), rng.uniform(4, 30))
    faint = rng.random() < 0.15  # white cards on white paper with no edge at all
    for c, q in zip(cards, quads):
        _paste(canvas, c, q)
        if not faint:
            _edge_shadow(canvas, q, rng, rng.uniform(0, 40), rng.choice([1, 2]))
    return canvas, quads, {"levels": rng.random() < 0.5}


def layout_desk(rng, bank):
    ar = rng.uniform(1.0, 1.8)
    H, W = (PAGE, int(PAGE / ar)) if rng.random() < 0.5 else (int(PAGE / ar), PAGE)
    canvas = background(rng, H, W)
    n = rng.choice([1, 2, 3, 4, 4, 6, 8, 9, 10])
    cards = [bank.card(rng) for _ in range(n)]
    long_px = rng.uniform(140, 420) if n > 1 else rng.uniform(300, 700)
    sizes = [_card_size(rng, c, long_px) for c in cards]
    if rng.random() < 0.5 and n > 2:  # tidy grid with small gaps
        cols = max(1, round(math.sqrt(n * W / H)))
        rows = math.ceil(n / cols)
        cw = max(s[0] for s in sizes)
        ch = max(s[1] for s in sizes)
        g = rng.uniform(3, 30)
        while (cols * (cw + g) > W * 0.95 or rows * (ch + g) > H * 0.95) and cw > 60:
            cw, ch, sizes = cw * 0.9, ch * 0.9, [(a * 0.9, b * 0.9) for a, b in sizes]
        ox = (W - cols * (cw + g)) / 2 + rng.uniform(-10, 10)
        oy = (H - rows * (ch + g)) / 2 + rng.uniform(-10, 10)
        ang = rng.uniform(-6, 6)
        quads = []
        for i, (w, h) in enumerate(sizes):
            r, c = divmod(i, cols)
            quads.append(_rect_quad(ox + c * (cw + g) + cw / 2, oy + r * (ch + g) + ch / 2, w, h, ang + rng.uniform(-2, 2)))
    else:
        quads = _place_free(rng, W, H, sizes, rng.choice([5, 15, 30, 90]), rng.uniform(5, 40))
    for c, q in zip(cards, quads):
        if rng.random() < 0.7:
            _drop_shadow(canvas, q, rng)
        _paste(canvas, c, q)
    return canvas, quads, {"perspective": True, "light": True}


def layout_single(rng, bank):
    ar = rng.uniform(1.0, 1.6)
    H, W = (int(PAGE / ar), PAGE) if rng.random() < 0.6 else (PAGE, int(PAGE / ar))
    canvas = background(rng, H, W)
    card = bank.card(rng)
    if card.shape[0] > card.shape[1] and rng.random() < 0.7:
        card = np.ascontiguousarray(np.rot90(card))
    frac = rng.uniform(0.45, 0.92)
    w, h = _card_size(rng, card, frac * min(W, H) * (1.6 if W > H else 1.0))
    if w > 0.95 * W:
        w, h = 0.95 * W, h * 0.95 * W / w
    if h > 0.95 * H:
        w, h = w * 0.95 * H / h, 0.95 * H
    q = _rect_quad(W / 2 + rng.uniform(-0.2, 0.2) * (W - w), H / 2 + rng.uniform(-0.2, 0.2) * (H - h), w, h,
                   rng.uniform(-12, 12))
    if rng.random() < 0.7:
        _drop_shadow(canvas, q, rng)
    _paste(canvas, card, q)
    if rng.random() < 0.3:  # sticker / caption tag over the photo (e.g. a year label)
        tw, th = rng.randint(60, 160), rng.randint(25, 60)
        x, y = rng.choice([(W - tw - 5, H - th - 5), (5, 5), (W - tw - 5, 5), (5, H - th - 5)])
        cv2.rectangle(canvas, (x, y), (x + tw, y + th), _rand_color(rng, 0, 255), -1)
        txt = np.zeros(canvas.shape[:2], np.uint8)  # putText draws on 8-bit images only
        cv2.putText(txt, str(rng.randint(1980, 2030)), (x + 8, y + th - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    th / 40, 255, 2, cv2.LINE_AA)
        a = (txt.astype(np.float32) / 255)[..., None]
        canvas[:] = canvas * (1 - a) + 255 * a
    return canvas, [q], {"perspective": True, "light": True}


def layout_empty(rng, bank):
    H, W = PAGE, int(PAGE / rng.uniform(1.0, 1.5))
    canvas = background(rng, H, W, "white" if rng.random() < 0.5 else None)
    if rng.random() < 0.5:  # a sheet of text that is not a card
        x0, y0 = rng.randint(0, W // 3), rng.randint(0, H // 3)
        cv2.rectangle(canvas, (x0, y0), (W - 1, H - 1), (250, 250, 250), -1)
        for y in range(y0 + 40, H - 20, rng.randint(18, 30)):
            cv2.line(canvas, (x0 + 30, y), (x0 + 30 + rng.randint(100, W), y), (60, 60, 60), rng.randint(2, 5))
    return canvas, [], {}


LAYOUTS = [(layout_packed, 0.42), (layout_gapped, 0.13), (layout_desk, 0.25), (layout_single, 0.13), (layout_empty, 0.07)]


def _perspective(img, quads, rng):
    H, W = img.shape[:2]
    d = rng.uniform(0.0, 0.08)
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    dst = src + np.float32([[rng.uniform(-d, d) * W, rng.uniform(-d, d) * H] for _ in range(4)])
    M = cv2.getPerspectiveTransform(src, dst)
    out = cv2.warpPerspective(img, M, (W, H), borderMode=cv2.BORDER_REFLECT)
    return out, [cv2.perspectiveTransform(q.reshape(-1, 1, 2), M).reshape(4, 2) for q in quads]


def finish(img: np.ndarray, rng: random.Random, opts: dict) -> np.ndarray:
    """Camera / scanner look: lighting, auto levels, blur, noise, JPEG."""
    H, W = img.shape[:2]
    if opts.get("light") and rng.random() < 0.6:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        cx, cy = rng.uniform(0, W), rng.uniform(0, H)
        r = np.hypot(xx - cx, yy - cy) / max(H, W)
        img = img * (1 - rng.uniform(0.1, 0.45) * r)[..., None]
    if opts.get("levels"):
        white = rng.uniform(205, 248)  # scanners stretch near-white paper to pure white
        img = img * (255.0 / white)
    img = img * rng.uniform(0.9, 1.08) + rng.uniform(-10, 10)
    img += np.array([rng.uniform(-6, 6) for _ in range(3)], np.float32)
    img = np.clip(img, 0, 255).astype(np.uint8)
    if rng.random() < 0.6:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.3, 1.3))
    if rng.random() < 0.5:
        n = np.random.default_rng(rng.randint(0, 2**31)).normal(0, rng.uniform(1, 5), img.shape)
        img = np.clip(img + n, 0, 255).astype(np.uint8)
    if rng.random() < 0.7:
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(35, 95)])
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return img


def labels(shape, quads) -> tuple[np.ndarray, np.ndarray]:
    """``mask`` = any card, ``core`` = card shrunk by CORE x short side (later cards cover earlier)."""
    H, W = shape[:2]
    mask = np.zeros((H, W), np.uint8)
    core = np.zeros((H, W), np.uint8)
    for q in quads:  # drawing order: later quads lie on top
        poly = np.round(q).astype(np.int32)
        side = min(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[3] - q[0]))
        m = max(2.0, CORE * side)
        x0, y0 = np.floor(q.min(0)).astype(int) - 2
        x1, y1 = np.ceil(q.max(0)).astype(int) + 3
        local = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(local, [poly - [x0, y0]], 1)
        dist = cv2.distanceTransform(local, cv2.DIST_L2, 5)
        loc_core = (dist > m).astype(np.uint8)
        # paste the in-page part
        px0, py0, px1, py1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        if px1 <= px0 or py1 <= py0:
            continue
        sl = (slice(py0 - y0, py1 - y0), slice(px0 - x0, px1 - x0))
        cov = local[sl].astype(bool)
        core[py0:py1, px0:px1][cov] = 0           # this card covers earlier cores
        core[py0:py1, px0:px1][loc_core[sl].astype(bool)] = 1
        mask[py0:py1, px0:px1][cov] = 1
    return mask, core


def make_page(rng: random.Random, bank: Bank):
    r, acc = rng.random(), 0.0
    for fn, p in LAYOUTS:
        acc += p
        if r < acc:
            break
    canvas, quads, opts = fn(rng, bank)
    if opts.get("perspective") and rng.random() < 0.7:
        canvas, quads = _perspective(canvas, quads, rng)
    img = finish(canvas, rng, opts)
    mask, core = labels(img.shape, quads)
    return img, mask, core, quads


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 2 and sys.argv[1] == "render-bank":
        render_bank(int(sys.argv[2]))
        print(f"{len(list(SYNTH_DIR.glob('*.png')))} synthetic cards in {SYNTH_DIR}")
        sys.exit()
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else WORK / "preview"
    out.mkdir(parents=True, exist_ok=True)
    bank = Bank(n_synth=60, seed=1)
    rng = random.Random(7)
    for i in range(12):
        img, mask, core, quads = make_page(rng, bank)
        vis = img.copy()
        vis[mask > 0] = (vis[mask > 0] * 0.7 + np.array([0, 80, 0]) * 0.3).astype(np.uint8)
        vis[core > 0] = (vis[core > 0] * 0.6 + np.array([200, 0, 0]) * 0.4).astype(np.uint8)
        cv2.imwrite(str(out / f"page{i:02d}.jpg"), img)
        cv2.imwrite(str(out / f"page{i:02d}_lab.jpg"), vis)
    print("wrote previews to", out)
