"""Cards already filed under a contact: turning one, and splitting a wrongly merged one off."""
from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from test_sides import _add_card, _add_upload


@pytest.fixture()
def conn(client):
    from app import db

    c = db.connect()
    yield c
    c.close()


FOUNDATION = {"name": "松本洋", "name_en": "Hiroshi Matsumoto", "company": "杉原千畝紀念財團", "title": "代表理事",
              "phones": [{"kind": "office", "number": "03-6432-5887", "ext": ""}], "emails": ["h.matsumoto@api-c.co.jp"]}
API = {"name": "松本洋", "name_en": "Hiroshi Matsumoto", "company": "株式会社APIコンサルタンツ", "title": "代表取締役社長",
       "phones": [{"kind": "office", "number": "03-6277-3730", "ext": ""},
                  {"kind": "mobile", "number": "090-9150-5618", "ext": ""}],
       "emails": ["h.matsumoto@api-c.co.jp"]}


def _two_cards_one_contact(client, conn, back=None):
    """The foundation card confirmed as a contact, then the API Consultants card merged into it."""
    with conn:
        uid = _add_upload(conn)
        a = _add_card(conn, uid, 1, 1, 400, 400, FOUNDATION, "松本洋 杉原千畝紀念財團")
        b = _add_card(conn, uid, 1, 2, 1600, 400, API, "松本洋 株式会社APIコンサルタンツ")
        bb = None
        if back:
            bb = _add_card(conn, uid, 2, 2, 900, 420, back, "Hiroshi Matsumoto API Consultants")
            conn.execute("UPDATE cards SET front_id=? WHERE id=?", (b, bb))
    cid = client.post(f"/api/cards/{a}/confirm", json={"mode": "new", "fields": FOUNDATION}).json()["contact_id"]
    r = client.post(f"/api/cards/{b}/confirm", json={"mode": "merge", "contact_id": cid, "fields": API})
    assert r.status_code == 200
    c = client.get(f"/api/contacts/{cid}").json()["contact"]
    assert c["company"] == "株式会社APIコンサルタンツ" and len(c["phones"]) == 3
    return cid, a, b, bb


def test_split_puts_the_merged_fields_back_and_makes_a_new_contact(client, conn):
    cid, a, b, bb = _two_cards_one_contact(client, conn, back={"name_en": "Hiroshi Matsumoto",
                                                               "company_en": "API Consultants Co., Ltd."})
    r = client.post(f"/api/cards/{b}/split").json()
    assert r["from"] == cid and r["kept"] == []

    old = client.get(f"/api/contacts/{cid}").json()
    assert old["contact"]["company"] == "杉原千畝紀念財團" and old["contact"]["title"] == "代表理事"
    assert [p["number"] for p in old["contact"]["phones"]] == ["03-6432-5887"]
    assert old["contact"]["emails"] == ["h.matsumoto@api-c.co.jp"]
    assert [k["id"] for k in old["cards"]] == [a]
    assert old["history"][0]["action"] == "split"

    new = client.get(f"/api/contacts/{r['id']}").json()
    assert new["contact"]["company"] == "株式会社APIコンサルタンツ"
    assert new["contact"]["company_en"] == "API Consultants Co., Ltd."           # from its back side
    assert sorted(p["number"] for p in new["contact"]["phones"]) == ["03-6277-3730", "090-9150-5618"]
    assert [k["id"] for k in new["cards"]] == [b, bb]                          # the back went along

    # searching finds each card under its own contact
    assert [x["id"] for x in client.get("/api/contacts?q=APIコンサルタンツ").json()["results"]] == [r["id"]]


def test_split_leaves_fields_edited_after_the_merge(client, conn):
    cid, a, b, _ = _two_cards_one_contact(client, conn)
    client.put(f"/api/contacts/{cid}", json={"fields": {"title": "理事長"}})
    r = client.post(f"/api/cards/{b}/split").json()
    assert r["kept"] == ["title"]
    c = client.get(f"/api/contacts/{cid}").json()["contact"]
    assert c["title"] == "理事長" and c["company"] == "杉原千畝紀念財團"


def test_the_last_card_of_a_contact_cannot_be_split_off(client, conn):
    cid, a, b, _ = _two_cards_one_contact(client, conn)
    assert client.post(f"/api/cards/{b}/split").status_code == 200
    assert client.post(f"/api/cards/{a}/split").status_code == 409
    with conn:
        uid = _add_upload(conn, filename="p.pdf")
        pending = _add_card(conn, uid, 1, 1, 400, 400, FOUNDATION)
    assert client.post(f"/api/cards/{pending}/split").status_code == 409     # not filed yet


def test_a_card_merged_into_a_contact_typed_in_by_hand_can_be_split_off(client, conn):
    cid = client.post("/api/contacts", json={"fields": FOUNDATION}).json()["id"]   # no card of its own
    with conn:
        uid = _add_upload(conn)
        b = _add_card(conn, uid, 1, 1, 400, 400, API)
    client.post(f"/api/cards/{b}/confirm", json={"mode": "merge", "contact_id": cid, "fields": API})
    r = client.post(f"/api/cards/{b}/split")
    assert r.status_code == 200
    old = client.get(f"/api/contacts/{cid}").json()
    assert old["cards"] == [] and old["contact"]["company"] == "杉原千畝紀念財團"


def test_a_wrongly_paired_back_splits_off_alone(client, conn):
    cid, a, b, bb = _two_cards_one_contact(client, conn, back={"name": "鈴木一郎", "company": "鈴木商事",
                                                               "emails": ["suzuki@suzuki.jp"]})
    r = client.post(f"/api/cards/{bb}/split").json()
    assert client.get(f"/api/contacts/{r['id']}").json()["contact"]["name"] == "鈴木一郎"
    assert [k["id"] for k in client.get(f"/api/contacts/{cid}").json()["cards"]] == [b, a]
    assert conn.execute("SELECT front_id FROM cards WHERE id=?", (bb,)).fetchone()[0] == 0


def test_turning_a_filed_card_turns_the_image_and_keeps_the_contact(client, conn, monkeypatch):
    from app import config, ingest
    from app.parser import Line

    cid, a, b, _ = _two_cards_one_contact(client, conn)
    path = config.data_file(conn.execute("SELECT image_path FROM cards WHERE id=?", (a,)).fetchone()[0])
    img = np.zeros((60, 100, 3), np.uint8)
    img[:, :10] = 255                                                          # a white stripe on the left
    ingest.imwrite(path, img)
    monkeypatch.setattr(ingest, "read_card", lambda im: [Line("Sugihara Foundation 杉原")])
    before = client.get(f"/api/contacts/{cid}").json()["contact"]

    assert client.post(f"/api/cards/{a}/turn?clockwise=true").status_code == 200
    out = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    assert out.shape[:2] == (100, 60) and out[:10].mean() > 200                # the stripe is now on top
    after = client.get(f"/api/contacts/{cid}").json()["contact"]
    assert {k: v for k, v in after.items() if k != "updated_at"} == {k: v for k, v in before.items() if k != "updated_at"}
    assert [x["id"] for x in client.get("/api/contacts?q=Sugihara Foundation").json()["results"]] == [cid]
    assert json.loads(conn.execute("SELECT parsed FROM cards WHERE id=?", (a,)).fetchone()[0])["company"] == "杉原千畝紀念財團"


def test_split_keeps_a_number_the_contact_had_even_if_the_card_wrote_it_differently(client, conn):
    own = dict(FOUNDATION, phones=[{"kind": "mobile", "number": "02-1234-5678", "ext": ""}])
    card = dict(API, phones=[{"kind": "office", "number": "0212345678", "ext": ""},
                             {"kind": "office", "number": "03-6277-3730", "ext": ""}])
    with conn:
        uid = _add_upload(conn)
        a = _add_card(conn, uid, 1, 1, 400, 400, own)
        b = _add_card(conn, uid, 1, 2, 1600, 400, card)
    cid = client.post(f"/api/cards/{a}/confirm", json={"mode": "new", "fields": own}).json()["contact_id"]
    client.post(f"/api/cards/{b}/confirm", json={"mode": "merge", "contact_id": cid, "fields": card})
    client.post(f"/api/cards/{b}/split")
    phones = client.get(f"/api/contacts/{cid}").json()["contact"]["phones"]
    assert [p["number"].replace("-", "") for p in phones] == ["0212345678"]


def test_split_without_a_merge_record_says_so(client, conn):
    cid, a, b, _ = _two_cards_one_contact(client, conn)
    other = client.post("/api/contacts", json={"fields": {"name": "松本洋"}}).json()["id"]
    client.post(f"/api/contacts/{cid}/merge-into/{other}")       # the whole contact folded into another
    r = client.post(f"/api/cards/{b}/split").json()
    assert "merge_record" in r["kept"]
