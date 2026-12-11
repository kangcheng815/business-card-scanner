"""Generate synthetic business-card scans for tests and demos.

python tests/make_samples.py [out_dir]   (default: tests/samples)

Produces single cards, an A4 "printer scan" with several cards, the same page as
a PDF, a phone-style photo (perspective, dark background, EXIF rotation) and an
upside-down scan. EXPECTED holds the ground truth used by the tests.
"""
from __future__ import annotations

import io
import math
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONTS = Path("C:/Windows/Fonts")
ZH = str(FONTS / "msjh.ttc")
ZH_BOLD = str(FONTS / "msjhbd.ttc")
KAI = str(FONTS / "kaiu.ttf")
EN = str(FONTS / "arial.ttf")
EN_BOLD = str(FONTS / "arialbd.ttf")

# (text, font, size, x, y)
CARDS = {
    "card_a": [
        ("宏達精密科技股份有限公司", ZH_BOLD, 40, 60, 50),
        ("Hongda Precision Technology Co., Ltd.", EN, 24, 60, 102),
        ("王小明", ZH_BOLD, 76, 60, 170),
        ("David Wang", EN, 32, 330, 205),
        ("業務部 經理", ZH, 32, 60, 275),
        ("Sales Manager", EN, 26, 300, 280),
        ("T: 02-2345-6789 #123    F: 02-2345-6780", EN, 26, 60, 370),
        ("M: 0912-345-678", EN, 26, 60, 410),
        ("E-mail: david.wang@hongda.com.tw", EN, 26, 60, 450),
        ("地址：114台北市內湖區瑞光路100號5樓", ZH, 26, 60, 495),
        ("www.hongda.com.tw", EN, 24, 60, 540),
    ],
    "card_b": [
        ("綠野設計工作室", ZH_BOLD, 44, 60, 60),
        ("林佳穎", ZH_BOLD, 72, 60, 170),
        ("設計總監", ZH, 34, 300, 200),
        ("手機 0933 222 111", ZH, 28, 60, 330),
        ("jiaying.lin@greenfield-design.com", EN, 28, 60, 380),
        ("台中市西屯區台灣大道三段99號12樓", ZH, 28, 60, 430),
        ("LINE ID: jiaying_lin", EN, 26, 60, 480),
    ],
    "card_c": [
        ("Acme Robotics Inc.", EN_BOLD, 46, 60, 55),
        ("Emily Chen", EN_BOLD, 56, 60, 170),
        ("Senior Software Engineer", EN, 30, 60, 245),
        ("Tel: +886-3-578-1234 ext. 501", EN, 26, 60, 340),
        ("Mobile: +886 922 111 333", EN, 26, 60, 380),
        ("emily.chen@acme-robotics.com", EN, 26, 60, 420),
        ("7F., No. 1, Lixing Rd., East Dist.,", EN, 26, 60, 470),
        ("Hsinchu City 300, Taiwan", EN, 26, 60, 505),
    ],
    "card_d": [  # same person as card_a, new job -> should merge via mobile number
        ("新創雲端股份有限公司", ZH_BOLD, 42, 60, 55),
        ("王小明", ZH_BOLD, 76, 60, 170),
        ("執行長", ZH, 34, 330, 205),
        ("David Wang  CEO", EN, 28, 60, 275),
        ("手機：0912-345-678", ZH, 28, 60, 370),
        ("david@cloudnew.io", EN, 28, 60, 420),
        ("台北市信義區松仁路7號20樓", ZH, 28, 60, 470),
    ],
    "card_e": [
        ("正義法律事務所", KAI, 46, 60, 55),
        ("歐陽志豪", KAI, 72, 60, 170),
        ("主持律師", KAI, 34, 360, 200),
        ("電話 (04)2222-3333  傳真 (04)2222-3334", ZH, 26, 60, 340),
        ("Email: ouyang@justicelaw.com.tw", EN, 26, 60, 390),
        ("台中市北區三民路三段129號3樓", ZH, 26, 60, 440),
        ("統一編號：12345678", ZH, 24, 60, 490),
    ],
}

# cards from the independent review: no company keyword, two mobiles, wrapped address, +886 轉
CARDS.update({
    "card_f": [
        ("BRIGHT HARBOR", EN_BOLD, 46, 60, 55), ("Michael Lin", EN_BOLD, 56, 60, 170),
        ("Head of Partnerships", EN, 30, 60, 245), ("T: +886-2-2345-6789 ext. 123", EN, 26, 60, 340),
        ("M: 0912 345 678 / 0955 111 222", EN, 26, 60, 380), ("E: michael.lin@brightharbor.com", EN, 26, 60, 420),
        ("12F, No. 88, Zhongxiao E. Rd. Sec. 4,", EN, 26, 60, 470), ("Da'an District, Taipei 106, Taiwan", EN, 26, 60, 505),
    ],
    "card_g": [
        ("大樹咖啡", ZH_BOLD, 50, 60, 55), ("陳雅婷", ZH_BOLD, 72, 60, 170), ("店長", ZH, 34, 330, 200),
        ("手機 0988-123-456", ZH, 28, 60, 330), ("手機 0922-654-321", ZH, 28, 60, 370),
        ("E：yating@bigtree.cafe", EN, 28, 60, 420), ("台南市中西區民權路二段", ZH, 28, 60, 470), ("55號1樓", ZH, 28, 60, 510),
    ],
    "card_h": [
        ("麗景國際貿易有限公司", ZH_BOLD, 42, 60, 55), ("Lijing International Trading Co., Ltd.", EN, 24, 60, 105),
        ("張惠如  Grace Chang", ZH_BOLD, 52, 60, 170), ("業務副理", ZH, 32, 60, 245),
        ("電話：+886-2-2345-6789 轉 123", ZH, 26, 60, 340), ("傳真：+886-2-2345-6700", ZH, 26, 60, 380),
        ("Email：grace@lijing.com.tw", ZH, 26, 60, 420), ("新北市板橋區文化路一段188號7樓", ZH, 26, 60, 470),
    ],
})

EXPECTED = {
    "card_a": {
        "name": "王小明", "name_en": "David Wang", "company": "宏達精密科技股份有限公司",
        "company_en": "Hongda Precision Technology Co., Ltd.", "department": "業務部",
        "title": "經理", "title_en": "Sales Manager",
        "emails": ["david.wang@hongda.com.tw"], "website": "www.hongda.com.tw",
        "phones": {"0223456789": "office", "0223456780": "fax", "0912345678": "mobile"},
        "address_contains": ["台北市", "瑞光路100號"],
    },
    "card_b": {
        "name": "林佳穎", "company": "綠野設計工作室", "title": "設計總監",
        "emails": ["jiaying.lin@greenfield-design.com"], "line_id": "jiaying_lin",
        "phones": {"0933222111": "mobile"}, "address_contains": ["台中市", "台灣大道"],
    },
    "card_c": {
        "name_en": "Emily Chen", "company_en": "Acme Robotics Inc.", "title_en": "Senior Software Engineer",
        "emails": ["emily.chen@acme-robotics.com"],
        "phones": {"035781234": "office", "0922111333": "mobile"},
        "address_en_contains": ["Lixing", "Hsinchu"],
    },
    "card_d": {
        "name": "王小明", "company": "新創雲端股份有限公司", "title": "執行長",
        "emails": ["david@cloudnew.io"], "phones": {"0912345678": "mobile"},
    },
    "card_e": {
        "name": "歐陽志豪", "company": "正義法律事務所", "title": "主持律師",
        "emails": ["ouyang@justicelaw.com.tw"], "tax_id": "12345678",
        "phones": {"0422223333": "office", "0422223334": "fax"},
    },
    "card_f": {
        "name_en": "Michael Lin", "company_en": "BRIGHT HARBOR", "title_en": "Head of Partnerships",
        "emails": ["michael.lin@brightharbor.com"],
        "phones": {"0223456789": "office", "0912345678": "mobile", "0955111222": "mobile"},
        "address_en_contains": ["Zhongxiao", "Taipei 106"],
    },
    "card_g": {  # Windows OCR drops 婷 from the bold name at every scale: name not checked
        "company": "大樹咖啡", "title": "店長", "emails": ["yating@bigtree.cafe"],
        "phones": {"0988123456": "mobile", "0922654321": "mobile"},
        "address_contains": ["民權路二段55號1樓"],
    },
    "card_h": {
        "name": "張惠如", "name_en": "Grace Chang", "company": "麗景國際貿易有限公司",
        "company_en": "Lijing International Trading Co., Ltd.", "title": "業務副理",
        "emails": ["grace@lijing.com.tw"], "phones": {"0223456789": "office", "0223456700": "fax"},
    },
}

CARD_W, CARD_H = 1050, 600


def render_card(name: str) -> Image.Image:
    img = Image.new("RGB", (CARD_W, CARD_H), (252, 252, 250))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, CARD_W, 14], fill=(30, 80, 150))
    for text, font, size, x, y in CARDS[name]:
        f = ImageFont.truetype(font, size)
        d.text((x, y), text, font=f, fill=(25, 25, 30))
    return img


def a4_page(names, border=True) -> Image.Image:
    page = Image.new("RGB", (2480, 3508), (250, 250, 250))
    slots = [(150, 200), (1300, 200), (150, 1100), (1300, 1100), (150, 2000), (1300, 2000)]
    rng = random.Random(7)
    for (x, y), n in zip(slots, names):
        card = render_card(n)
        if border:  # what a real scan shows: a faint edge + shadow around the card
            framed = Image.new("RGB", (CARD_W + 8, CARD_H + 8), (175, 175, 175))
            framed.paste(card, (4, 4))
            card = framed
        angle = rng.uniform(-3, 3)
        rot = card.convert("RGBA").rotate(angle, expand=True, resample=Image.BICUBIC)
        page.paste(rot, (x, y), rot)
    return page


def phone_photo(name: str) -> Image.Image:
    """Card on a dark desk, perspective-distorted, saved sideways with EXIF orientation=6."""
    import cv2

    card = np.array(render_card(name))[:, :, ::-1]
    W, H = 2000, 1500
    bg = np.zeros((H, W, 3), np.uint8)
    yy, xx = np.mgrid[0:H, 0:W]
    bg[..., 0] = (60 + 30 * np.sin(xx / 90.0)).astype(np.uint8)
    bg[..., 1] = (45 + 20 * np.sin(xx / 70.0 + yy / 200.0)).astype(np.uint8)
    bg[..., 2] = (35 + 15 * np.cos(yy / 120.0)).astype(np.uint8)
    noise = np.random.default_rng(3).integers(0, 18, (H, W, 3), dtype=np.uint8)
    bg = cv2.add(bg, noise)
    src = np.float32([[0, 0], [CARD_W, 0], [CARD_W, CARD_H], [0, CARD_H]])
    dst = np.float32([[430, 300], [1640, 380], [1580, 1130], [380, 1010]])
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(card, M, (W, H))
    mask = cv2.warpPerspective(np.full((CARD_H, CARD_W), 255, np.uint8), M, (W, H))
    bg[mask > 0] = warped[mask > 0]
    bg = cv2.GaussianBlur(bg, (3, 3), 0)
    img = Image.fromarray(bg[:, :, ::-1])
    # store pixels rotated 90deg CCW + EXIF "rotate 90 CW to display" (what phones do)
    return img.rotate(90, expand=True)


def save_jpeg_with_orientation(img: Image.Image, path: Path, orientation: int):
    exif = Image.Exif()
    exif[0x0112] = orientation
    img.save(path, "JPEG", quality=88, exif=exif.tobytes())


def main(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    for n in CARDS:
        render_card(n).save(out / f"{n}.png")
    page = a4_page(["card_a", "card_b", "card_c", "card_e"])
    page.save(out / "scan_a4_four_cards.png")
    page.save(out / "scan_a4_four_cards.pdf", "PDF", resolution=300)
    a4_page(["card_a", "card_c"], border=False).save(out / "scan_a4_no_border.jpg", quality=90)
    save_jpeg_with_orientation(phone_photo("card_b"), out / "phone_photo_card_b.jpg", 6)
    render_card("card_c").rotate(180).save(out / "upside_down_card_c.png")
    render_card("card_d").save(out / "card_d_new_job.jpg", quality=90)
    print(f"samples written to {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "samples")
