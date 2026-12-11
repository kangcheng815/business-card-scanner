"""OCR engine choice, and the RapidOCR reader that runs on a NAS / Linux / Docker."""
from __future__ import annotations

import importlib.util

import cv2
import numpy as np
import pytest
from conftest import SAMPLES

from app import config, ingest, ocr, ocr_rapid
from app.normalize import phone_digits
from app.parser import Line, parse_card

needs_rapid = pytest.mark.skipif(importlib.util.find_spec("rapidocr") is None, reason="rapidocr not installed")


@pytest.fixture()
def engine(monkeypatch):
    """Switch the OCR engine setting for one test."""
    def use(name: str):
        monkeypatch.setattr(config, "OCR_ENGINE", name)
        ocr.reset()
    yield use
    ocr.reset()


def test_unknown_engine_setting_is_reported(engine):
    engine("tesseract")
    assert "ocr_engine" in ocr.problem()
    with pytest.raises(RuntimeError):
        ocr.recognize(np.zeros((60, 60, 3), np.uint8))


@needs_rapid
def test_auto_falls_back_to_rapidocr_without_windows_ocr(engine, monkeypatch):
    monkeypatch.setattr(ocr, "_windows_problem", lambda: "Windows OCR 只能在 Windows 上使用")
    engine("auto")
    assert ocr.engine() == "rapidocr" and ocr.problem() == ""
    assert ocr.alt_long_sides() == ()  # one pass per card


def test_windows_engine_off_windows_is_a_clear_problem(engine, monkeypatch):
    monkeypatch.setattr(ocr.sys, "platform", "linux")
    engine("windows")
    assert "Windows" in ocr.problem()


# ---------------------------------------------------------------- turning boxes into lines

def _w(text, x0, x1):
    return (text, 0.99, [[x0, 0], [x1, 0], [x1, 20], [x0, 20]])


def test_spaces_put_back_between_latin_words():
    words = [_w("T:02-2345-6789", 0, 185), _w("#123", 196, 249), _w("F:02-2345-6780", 280, 465)]
    text = ocr_rapid.join_words("T:02-2345-6789#123F:02-2345-6780", words, 24)
    assert text == "T:02-2345-6789 #123 F:02-2345-6780"
    assert ocr_rapid.join_words("M: 0912", [_w("M:", 0, 30), _w("0912", 33, 90)], 24) == "M: 0912"


def test_chinese_line_is_not_split_by_rough_character_boxes():
    chars = "114台北市內湖區"
    words = [_w(c, 27 * i, 27 * i + 20) for i, c in enumerate(chars)]  # 7 px apart, line 27 px high
    assert ocr_rapid.join_words(chars, words, 27) == chars
    wide = [_w("王", 0, 40), _w("小", 42, 82), _w("明", 84, 124), _w("經", 190, 230), _w("理", 232, 272)]
    assert ocr_rapid.join_words("王小明經理", wide, 50) == "王小明 經理"


def test_letter_spaced_labels_are_rejoined():
    # the detector reads the first characters of 地　址 / 電　話 / 傳　真 as one column: 地電傳
    column = ocr_rapid._vertical("地電傳", x=290, y=513, w=56, h=150)
    assert [l.text for l in column] == ["地", "電", "傳"]
    rest = [Line("址：台北市和平東路1段162號", 421, 516, 629, 51), Line("話:(02)7734-3421", 423, 563, 314, 46),
            Line("真:(02)2392-1015", 425, 609, 314, 46)]
    lines = ocr.reading_order(ocr_rapid.join_spaced_chars(column + rest))
    assert [l.text for l in lines] == ["地址：台北市和平東路1段162號", "電話:(02)7734-3421", "傳真:(02)2392-1015"]
    p = parse_card([Line("國立範例大學", 0, 300, 600, 80), Line("陳大文", 0, 400, 300, 100)] + lines)
    assert {(phone_digits(x["number"]), x["kind"]) for x in p["phones"]} == {("0277343421", "office"),
                                                                          ("0223921015", "fax")}
    assert p["address"] == "台北市和平東路1段162號"


def test_text_on_its_side_is_dropped():
    assert ocr_rapid._vertical("Hongda Precision", x=0, y=0, w=30, h=400) == []
    assert ocr_rapid._vertical("宏達精密", x=0, y=0, w=30, h=400) == []  # 100 px a character in a 30 px column


# ------------------------------------------------------------------- RapidOCR on real pixels

@needs_rapid
@pytest.mark.parametrize("quarter_turns", [0, 1, 2, 3])
def test_rapidocr_reads_a_card_turned_any_way(engine, quarter_turns):
    engine("rapidocr")
    img = np.ascontiguousarray(np.rot90(cv2.imread(str(SAMPLES / "card_a.png")), quarter_turns))
    cards = ingest.process_bytes(cv2.imencode(".png", img)[1].tobytes(), "card.png", split=False)
    assert len(cards) == 1 and (cards[0].rotation // 90 + quarter_turns) % 4 == 0
    p = parse_card(cards[0].lines)
    assert p["name"] == "王小明" and p["company"] == "宏達精密科技股份有限公司"
    assert p["emails"] == ["david.wang@hongda.com.tw"]
    assert {phone_digits(x["number"]) for x in p["phones"]} >= {"0223456789", "0223456780", "0912345678"}
