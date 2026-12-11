"""Field parser vs. common OCR slips (seen when a crop moves by a few pixels)."""
from __future__ import annotations

from app.normalize import phone_digits
from app.parser import Line, parse_card


def _card(*texts):
    return parse_card([Line("綠野設計工作室", y=0, h=40), Line("林佳穎", y=60, h=60)]
                      + [Line(t, y=150 + 40 * i, h=24) for i, t in enumerate(texts)])


def test_ones_read_as_capital_i():
    p = _card("手機 0933 222 III", "jiaying.lin@greenfield-design.com")
    assert [phone_digits(x["number"]) for x in p["phones"]] == ["0933222111"]
    assert p["phones"][0]["kind"] == "mobile"
    assert p["emails"] == ["jiaying.lin@greenfield-design.com"]  # emails untouched


def test_zero_read_as_capital_o():
    p = _card("電話：02-27O8-6512")
    assert [phone_digits(x["number"]) for x in p["phones"]] == ["0227086512"]


def test_line_id_with_the_i_dropped():
    assert _card("LINE D: jiaying_lin")["line_id"] == "jiaying_lin"
    assert _card("LINE ID: jiaying_lin")["line_id"] == "jiaying_lin"


def test_words_with_l_and_o_are_not_numbers():
    p = _card("Hillside Rd. No. 100", "Office 2F")
    assert p["phones"] == []


def test_bar_between_numbers_is_a_separator_not_a_one():
    def digits(*texts):
        return sorted(phone_digits(x["number"]) for x in _card(*texts)["phones"])

    assert digits("Tel: 02-2345-6789 | Fax: 02-2345-6780") == ["0223456780", "0223456789"]
    assert digits("02-2345-6789 | 0912-345-678") == ["0223456789", "0912345678"]
    assert digits("T 02-2345-6789 | E jy@greenfield.com") == ["0223456789"]
    assert digits("T 02-2345-6789 I 0912-345-678") == ["0223456789", "0912345678"]  # lone I between numbers
    extra = _card("Since 1999 | 2024")["extra"]
    assert "1999" in extra and "2024" in extra and "1999 1 2024" not in extra
