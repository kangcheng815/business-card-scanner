"""Japanese cards: Windows OCR cannot read kana, so a card that looks Japanese is read again with
RapidOCR (ingest.japanese_reading), and the parser knows Japanese companies, titles, addresses,
phone numbers and names. Cards here are made up."""
from __future__ import annotations

import json

import numpy as np
import pytest

from app import ingest, ocr
from app.normalize import phone_digits
from app.parser import Line, parse_card


def _row(texts, y, h=24, x=40, gap=12):
    """Boxes side by side on one row."""
    out = []
    for t in texts:
        w = h * len(t)
        out.append(Line(t, x, y, w, h))
        x += w + gap
    return out


JA_CARD = [
    Line("株式会社ミナトシステムズ", 40, 20, 400, 30),
    Line("営業本部 第二営業部", 40, 70, 300, 22),
    Line("代表取締役", 40, 100, 150, 22),
    *_row(["佐藤", "健太"], 140, h=48, gap=40),       # a name printed with a wide gap
    Line("〒105-0011", 40, 220, 160, 20),
    Line("東京都港区芝公園4-2-8 芝ビル3F", 40, 245, 420, 20),
    Line("TEL 03-1234-5678 FAX 03-1234-5679", 40, 270, 420, 20),
    Line("携帯 080-1234-5678", 40, 295, 300, 20),
    Line("e-mailk.sato@minato-sys.co.jp", 40, 320, 420, 20),
]


def test_japanese_card_fields():
    p = parse_card(JA_CARD)
    assert p["company"] == "株式会社ミナトシステムズ"
    assert p["name"] == "佐藤健太"
    assert "代表取締役" in p["title"]
    assert p["address"].startswith("〒105-0011") or p["address"].startswith("東京都港区芝公園")
    assert "東京都港区芝公園4-2-8" in p["address"]
    kinds = {phone_digits(x["number"]): x["kind"] for x in p["phones"]}
    assert kinds == {"0312345678": "office", "0312345679": "fax", "08012345678": "mobile"}
    assert p["emails"] == ["k.sato@minato-sys.co.jp"]


def test_name_pieces_are_joined_only_on_japanese_cards():
    zh = [Line("宏達電子股份有限公司", 40, 20, 400, 30), *_row(["中山", "大道"], 140, h=48, gap=40),
          Line("台北市中山區南京東路100號", 40, 245, 420, 20)]
    p = parse_card(zh)
    assert p["name"] != "中山大道"
    ja = [Line("株式会社テスト", 0, 0, 200, 30), Line("小川町", 0, 40, 90, 24), Line("佐藤健太", 0, 80, 160, 40)]
    assert parse_card(ja)["name"] == "佐藤健太"  # 小川町 is a place


def test_japanese_mobile_without_label():
    p = parse_card([Line("株式会社テスト", 0, 0, 200, 30), Line("090-1111-2222", 0, 40, 200, 20)])
    assert p["phones"][0]["kind"] == "mobile"
    p = parse_card([Line("宏達電子股份有限公司", 0, 0, 200, 30), Line("02-2345-6789", 0, 40, 200, 20)])
    assert p["phones"][0]["kind"] == "office"


def test_chinese_cards_are_not_taken_for_japanese():
    from app.parser import JA_CARD

    for text in ("陳大文\n總經理\nTel 02ー2345-6789",          # a dash read as ー
                 "王小明\n成都市高新区天府大道1号",
                 "高雄市前鎮區都會路100號 市場",
                 "新竹市東區道路巷123號 市",
                 "桃園市桃園區府前路1號 市政府"):
        assert not ingest.looks_japanese(text), text
        assert not ingest.JA_WORDS.search(text), text
        assert not JA_CARD.search(text), text


def test_legal_form_alone_or_a_job_description_is_not_the_company():
    p = parse_card([Line("、一 公益財団法人", 0, 0, 200, 20), Line("日本台湾交流協会", 0, 30, 300, 36),
                    Line("佐藤健太", 0, 80, 160, 40)])
    assert p["company"] == "日本台湾交流協会"
    p = parse_card([Line("株式会社丸山", 0, 0, 200, 30), Line("兼 関連会社·関連事業統轄担当", 0, 40, 300, 20)])
    assert p["company"] == "株式会社丸山"


def test_daibiao_in_a_chinese_title_does_not_label_a_number():
    assert parse_card([Line("王小明"), Line("業務代表 12345678")])["phones"] == []


# ---------------------------------------------------------------- engine choice

GARBLED = ["工歹 亍亻 久亍厶", "佐藤 健太", "丿 亻 株式会社", "亍105-0011 東京都港区芝公園4-2-8"]
RAPID = [Line("エグゼクティブマネージャー", 0, 0, 300, 20), Line("佐藤健太", 0, 30, 100, 40),
         Line("ミナト株式会社", 0, 80, 200, 20)]


@pytest.fixture()
def windows(monkeypatch):
    calls = []
    monkeypatch.setattr(ocr, "engine", lambda: "windows")

    def rapid(img):
        calls.append(1)
        return rapid.result
    rapid.result = RAPID
    monkeypatch.setattr(ocr, "recognize_rapid", rapid)
    return rapid, calls


def _lines(texts):
    return [Line(t) for t in texts]


def test_japanese_card_is_read_again_with_rapidocr(windows):
    img = np.zeros((10, 10, 3), np.uint8)
    assert ingest.japanese_reading(img, _lines(GARBLED)) == RAPID


def test_chinese_card_is_not_read_again(windows):
    rapid, calls = windows
    img = np.zeros((10, 10, 3), np.uint8)
    assert ingest.japanese_reading(img, _lines(["王小明", "宏達電子股份有限公司", "台北市信義路100號"])) is None
    assert calls == []


def test_rapid_reading_without_japanese_or_in_single_characters_is_not_used(windows):
    rapid, _ = windows
    img = np.zeros((10, 10, 3), np.uint8)
    rapid.result = _lines(["王小明", "宏達電子股份有限公司"])  # simplified-looking card, not Japanese
    assert ingest.japanese_reading(img, _lines(["会社 营业部 区"])) is None
    rapid.result = _lines(list("東京都千代田区ビルセンター"))  # vertical card, one character per line
    assert ingest.japanese_reading(img, _lines(GARBLED)) is None


def test_rapidocr_failure_keeps_the_windows_reading(windows, monkeypatch):
    def broken(img):
        raise RuntimeError("onnx failed")
    monkeypatch.setattr(ocr, "recognize_rapid", broken)
    monkeypatch.setattr(ocr, "recognize", lambda img, *a: _lines(GARBLED))
    monkeypatch.setattr(ocr, "alt_long_sides", lambda: ())
    assert [l.text for l in ingest.read_card(np.zeros((10, 10, 3), np.uint8))] == GARBLED


def test_rapidocr_engine_never_reads_twice(monkeypatch):
    monkeypatch.setattr(ocr, "engine", lambda: "rapidocr")
    monkeypatch.setattr(ocr, "recognize_rapid", lambda img: pytest.fail("read twice"))
    assert ingest.japanese_reading(np.zeros((10, 10, 3), np.uint8), _lines(GARBLED)) is None


# ---------------------------------------------------------------- existing cards

def test_reread_updates_pending_japanese_cards_only(client, windows):
    from app import db, review
    from test_sides import _add_card, _add_upload

    conn = db.connect()
    with conn:
        uid = _add_upload(conn)
        ja = _add_card(conn, uid, 1, 1, 300, 300, {"name": "力冫卜"}, "\n".join(GARBLED))
        done = _add_card(conn, uid, 1, 2, 900, 300, {"name": "力冫卜"}, "\n".join(GARBLED))
        zh = _add_card(conn, uid, 1, 3, 300, 900, {"name": "王小明"}, "王小明\n宏達電子股份有限公司")
        conn.execute("UPDATE cards SET status='confirmed' WHERE id=?", (done,))
    assert review.reread_japanese(log=lambda m: None) == [ja]
    rows = {r["id"]: r for r in conn.execute("SELECT * FROM cards")}
    assert json.loads(rows[ja]["parsed"])["name"] == "佐藤健太"
    assert "ミナト株式会社" in rows[ja]["ocr_text"]
    assert rows[done]["ocr_text"] == "\n".join(GARBLED)          # confirmed: left alone
    assert json.loads(rows[zh]["parsed"])["name"] == "王小明"
    _, calls = windows
    calls.clear()
    assert review.reread_japanese(log=lambda m: None) == []      # already read: not read again
    assert calls == []
    conn.close()


def test_reread_skips_an_unreadable_image(client, windows):
    from app import config, db, review
    from test_sides import _add_card, _add_upload

    conn = db.connect()
    with conn:
        uid = _add_upload(conn)
        bad = _add_card(conn, uid, 1, 1, 300, 300, {}, "\n".join(GARBLED))
        good = _add_card(conn, uid, 1, 2, 900, 300, {}, "\n".join(GARBLED))
    path = config.data_file(conn.execute("SELECT image_path FROM cards WHERE id=?", (bad,)).fetchone()[0])
    path.write_bytes(b"not an image")
    assert review.reread_japanese(log=lambda m: None) == [good]
    conn.close()
