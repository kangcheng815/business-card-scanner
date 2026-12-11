"""Regressions from the independent reviews: wrong merges, CSV injection, races, parser gaps."""
from __future__ import annotations

import json

from conftest import SAMPLES

from app import db, worker
from app.parser import Line, parse_card


def _contact(client, **fields) -> int:
    r = client.post("/api/contacts", json={"fields": fields})
    assert r.status_code == 200, r.text
    return r.json()["id"]


def _pending_card(parsed: dict) -> int:
    """Put a card straight into the review queue (no OCR needed)."""
    with db.tx() as conn:
        up = conn.execute(
            "INSERT INTO uploads(filename, sha256, stored_path, status, created_at) VALUES ('t.png', ?, '', 'done', ?)",
            (str(id(parsed)), db.now()),
        ).lastrowid
        return conn.execute(
            "INSERT INTO cards(upload_id, image_path, ocr_text, parsed, created_at) VALUES (?, '', '', ?, ?)",
            (up, json.dumps(parsed, ensure_ascii=False), db.now()),
        ).lastrowid


def _get(client, cid):
    return client.get(f"/api/contacts/{cid}").json()["contact"]


def test_shared_mailbox_is_not_identity(client):
    cid = _contact(client, name="李大華", company="宏達", emails=["info@hongda.com"])
    m = client.post("/api/match", json={"fields": {"name": "趙六", "company": "別家", "emails": ["info@hongda.com"]}}).json()
    assert m and not m[0]["strong"] and "公司共用信箱相同" in m[0]["reasons"]
    _pending_card({"name": "趙六", "company": "別家", "emails": ["info@hongda.com"], "phones": []})
    res = client.post("/api/review/confirm-all").json()
    assert res["merged"] == 0 and res["left"] == 1
    assert _get(client, cid)["name"] == "李大華"


def test_shared_mailbox_variants(client):
    for i, e in enumerate(["info.tw@x.com", "contact-us@x.com", "cservice@x.com", "sales_tw@x.com"]):
        _contact(client, name=f"甲{i}", emails=[e])
        m = client.post("/api/match", json={"fields": {"emails": [e]}}).json()
        assert m and not m[0]["strong"], e
    _contact(client, name="乙", emails=["david.sales@x.com"])  # a person whose name part says sales
    m = client.post("/api/match", json={"fields": {"emails": ["david.sales@x.com"]}}).json()
    assert m[0]["strong"]


def test_different_name_never_auto_merges(client):
    cid = _contact(client, name="王小明", company="宏達", phones=[{"kind": "mobile", "number": "0912-345-678"}])
    m = client.post("/api/match", json={"fields": {"name": "王大明", "phones": [{"kind": "mobile", "number": "0912345678"}]}}).json()
    assert not m[0]["strong"] and any("姓名不同" in r for r in m[0]["reasons"])
    _pending_card({"name": "王大明", "company": "新公司", "phones": [{"kind": "mobile", "number": "0912345678"}], "emails": []})
    assert client.post("/api/review/confirm-all").json()["left"] == 1
    assert _get(client, cid)["name"] == "王小明"
    _pending_card({"name": "王小明", "company": "新公司", "phones": [{"kind": "mobile", "number": "0912345678"}], "emails": []})
    assert client.post("/api/review/confirm-all").json()["merged"] == 1
    assert _get(client, cid)["company"] == "新公司"


def test_merge_into_deleted_refused_and_notes_kept(client):
    a = _contact(client, name="甲", note="重要備註", tags="VIP")
    b = _contact(client, name="甲", note="另一筆", tags="客戶")
    c = _contact(client, name="丙")
    client.delete(f"/api/contacts/{c}")
    assert client.post(f"/api/contacts/{a}/merge-into/{c}").status_code == 400
    assert client.post(f"/api/contacts/{a}/merge-into/{b}").status_code == 200
    merged = _get(client, b)
    assert "重要備註" in merged["note"] and "另一筆" in merged["note"]
    assert set(merged["tags"].split()) == {"VIP", "客戶"}
    assert client.post("/api/contacts/99999/restore").status_code == 404


def test_confirm_twice_and_extra_text_to_note(client):
    card = _pending_card({"name": "林一", "phones": [], "emails": [], "extra": "BRIGHT HARBOR"})
    r = client.post(f"/api/cards/{card}/confirm", json={"mode": "new", "fields": {"name": "林一", "extra": "BRIGHT HARBOR"}})
    assert r.status_code == 200
    assert "BRIGHT HARBOR" in _get(client, r.json()["contact_id"])["note"]
    assert client.post(f"/api/cards/{card}/confirm", json={"mode": "new"}).status_code == 409
    assert client.post(f"/api/cards/{card}/discard").status_code == 409


def test_csv_formula_injection(client):
    _contact(client, name="=HYPERLINK(\"http://x\")", phones=[{"kind": "office", "number": "+886-2-2345-6789"}])
    text = client.get("/api/contacts/export.csv").content.decode("utf-8-sig")
    assert "'=HYPERLINK" in text and "'+886-2-2345-6789" in text


def test_reupload_after_discard_and_bad_types(client):
    files = [("files", ("card_c.png", (SAMPLES / "card_c.png").read_bytes(), "image/png"))]
    client.post("/api/uploads", files=files)
    worker.run_until_idle()
    card = client.get("/api/review").json()["cards"][0]
    client.post(f"/api/cards/{card['id']}/discard")
    again = client.post("/api/uploads", files=files).json()
    assert again[0]["status"] == "queued"  # every card was discarded, so it may be read again
    worker.run_until_idle()
    assert client.post("/api/uploads", files=files).json()[0]["status"] == "duplicate"
    cid = _contact(client, name="X")
    r = client.put(f"/api/contacts/{cid}", json={"fields": {"phones": 5, "emails": "a@b.c"}})
    assert r.status_code == 200 and _get(client, cid)["phones"] == []


def test_big_logo_text_is_company_not_name():
    """ALL-CAPS brand line bigger than the person's name: brand -> company, person -> name."""
    lines = [Line("BRIGHT HARBOR", h=46), Line("Amy Lin", h=30), Line("Head of Partnerships", h=24),
             Line("amy@brightharbor.com", h=22)]
    r = parse_card(lines)
    assert r["name_en"] == "Amy Lin" and r["company_en"] == "BRIGHT HARBOR"


def test_static_files_are_revalidated(client):
    # a phone kept an old app.js from its cache; the new rotate answer broke it
    # ("Cannot read properties of undefined (reading 'phones')")
    for path in ("/static/app.js", "/static/style.css"):
        r = client.get(path)
        assert r.status_code == 200 and r.headers["cache-control"] == "no-cache"
        again = client.get(path, headers={"If-None-Match": r.headers["etag"]})
        assert again.status_code == 304
