"""API flow: upload, OCR queue, review/merge, search, export, inbox folder, manual re-cut."""
from __future__ import annotations

import os
import time

from conftest import SAMPLES

from app import config, worker


def _upload(client, *names, split=True):
    files = [("files", (n, (SAMPLES / n).read_bytes(), "application/octet-stream")) for n in names]
    r = client.post("/api/uploads", files=files, data={"split": str(split).lower()})
    assert r.status_code == 200, r.text
    worker.run_until_idle()
    return r.json()


def test_full_flow(client):
    # no login: the page is open on the office network
    assert client.get("/api/contacts").status_code == 200
    assert client.get("/api/session").status_code == 404  # account endpoints are gone

    # printer scan with 4 cards -> 4 pending cards
    up = _upload(client, "scan_a4_four_cards.pdf")
    assert up[0]["status"] == "queued"
    ups = client.get("/api/uploads").json()["uploads"]
    assert ups[0]["status"] == "done" and ups[0]["card_count"] == 4
    rev = client.get("/api/review").json()
    assert rev["count"] == 4
    assert all(not c["matches"] for c in rev["cards"])
    assert all(len(c["quad"]) == 4 for c in rev["cards"])  # each card remembers where it was cut
    assert client.get(f"/api/cards/{rev['cards'][0]['id']}/image").headers["content-type"] == "image/jpeg"

    # same file again is skipped
    dup = _upload(client, "scan_a4_four_cards.pdf")
    assert dup[0]["status"] == "duplicate"

    res = client.post("/api/review/confirm-all").json()
    assert res == {"new": 4, "merged": 0, "left": 0}
    assert client.get("/api/stats").json()["contacts"] == 4

    # 王小明 changed job: new card shares the mobile number -> strong match
    _upload(client, "card_d_new_job.jpg")
    card = client.get("/api/review").json()["cards"][0]
    m = card["matches"][0]
    assert m["strong"] and "手機相同" in m["reasons"] and m["contact"]["company"] == "宏達精密科技股份有限公司"
    assert client.post(f"/api/cards/{card['id']}/confirm", json={"mode": "merge", "contact_id": m["contact_id"]}).status_code == 200
    detail = client.get(f"/api/contacts/{m['contact_id']}").json()
    c = detail["contact"]
    assert c["company"] == "新創雲端股份有限公司" and c["title"] == "執行長"
    assert "david@cloudnew.io" in c["emails"] and "david.wang@hongda.com.tw" in c["emails"]
    assert len(detail["cards"]) == 2
    merge = [h for h in detail["history"] if h["action"] == "merge"][0]
    assert merge["changes"]["company"] == ["宏達精密科技股份有限公司", "新創雲端股份有限公司"]
    assert client.post(f"/api/cards/{card['id']}/confirm", json={"mode": "new"}).status_code == 409

    def names(q):
        return [x["name"] or x["name_en"] for x in client.get("/api/contacts", params={"q": q}).json()["results"]]

    assert names("王小明") == ["王小明"]
    assert names("新創") == ["王小明"]
    assert names("宏達") == ["王小明"]            # old company still findable
    assert names("0912345678") == ["王小明"]      # digits only
    assert names("0912-345-678") == ["王小明"]
    assert names("律師") in (["歐陽志家"], ["歐陽志豪"])
    assert names("台中") and set(names("台中")) <= {"林佳穎", "歐陽志家", "歐陽志豪"}
    assert names("emily") == ["Emily Chen"]
    assert names("公司:Acme") == ["Emily Chen"]
    assert names("公司:王小明") == []
    assert names("職稱:總監") == ["林佳穎"]
    assert names("acme-robotics.com") == ["Emily Chen"]
    assert names("ＡＣＭＥ") == ["Emily Chen"]   # full-width input
    assert names("Hsinchu Engineer") == ["Emily Chen"]
    assert names("不存在的公司") == []

    cid = m["contact_id"]
    r = client.put(f"/api/contacts/{cid}", json={"fields": {"tags": "VIP 客戶", "note": "2026 展覽認識"}})
    assert r.json()["changes"]["tags"] == ["", "VIP 客戶"]
    assert names("VIP") == ["王小明"]
    client.delete(f"/api/contacts/{cid}")
    assert names("王小明") == []
    client.post(f"/api/contacts/{cid}/restore")
    assert names("王小明") == ["王小明"]

    csv_text = client.get("/api/contacts/export.csv").content.decode("utf-8-sig")
    assert "王小明" in csv_text and "Emily Chen" in csv_text and csv_text.count("\n") == 5
    vcf = client.get(f"/api/contacts/{cid}/vcard").text
    assert "BEGIN:VCARD" in vcf and "FN:王小明" in vcf and "TEL;TYPE=CELL:0912-345-678" in vcf


def test_rescan_merges_and_discard(client):
    _upload(client, "card_a.png")
    client.post("/api/review/confirm-all")
    _upload(client, "scan_a4_no_border.jpg")
    rev = client.get("/api/review").json()
    assert rev["count"] == 2
    a = [c for c in rev["cards"] if c["parsed"]["name"] == "王小明"][0]
    assert a["matches"] and a["matches"][0]["strong"]
    other = [c for c in rev["cards"] if c["id"] != a["id"]][0]
    assert client.post(f"/api/cards/{other['id']}/discard").status_code == 200
    assert client.post("/api/review/confirm-all").json() == {"new": 0, "merged": 1, "left": 0}
    assert client.get("/api/stats").json()["contacts"] == 1


def test_unsupported_file_and_inbox(client):
    r = client.post("/api/uploads", files=[("files", ("notes.txt", b"hello", "text/plain"))])
    assert r.json()[0]["status"] == "error"
    config.INBOX_DIR.mkdir(parents=True, exist_ok=True)
    target = config.INBOX_DIR / "掃描0001.png"
    target.write_bytes((SAMPLES / "card_c.png").read_bytes())
    old = time.time() - 120
    os.utime(target, (old, old))
    assert worker.scan_inbox() == 0  # even an old time stamp needs a second, unchanged sighting
    assert worker.scan_inbox() == 1
    assert not target.exists()
    worker.run_until_idle()
    rev = client.get("/api/review").json()
    assert rev["count"] == 1 and rev["cards"][0]["parsed"]["name_en"] == "Emily Chen"
    assert rev["cards"][0]["source"] == "inbox"


def test_inbox_waits_for_file_to_settle(client):
    config.INBOX_DIR.mkdir(parents=True, exist_ok=True)
    f = config.INBOX_DIR / "half.jpg"
    f.write_bytes((SAMPLES / "card_d_new_job.jpg").read_bytes())
    t = time.time() - 12
    os.utime(f, (t, t))
    assert worker.scan_inbox() == 0  # first sighting: remember size/time, don't read yet
    with open(f, "ab") as fh:        # still being written by the scanner
        fh.write(b"\0" * 10)
    os.utime(f, (t, t))
    assert worker.scan_inbox() == 0  # size changed -> wait again
    assert worker.scan_inbox() == 1  # unchanged since last scan -> import
    worker.run_until_idle()


def test_manual_recut(client):
    """Whole page treated as one card -> a person draws the 4 card boxes -> 4 cards."""
    _upload(client, "scan_a4_four_cards.png", split=False)
    rev = client.get("/api/review").json()
    assert rev["count"] == 1
    card = rev["cards"][0]
    info = client.get(f"/api/uploads/{card['upload_id']}/pages/1").json()
    assert info["width"] == 2480 and info["height"] == 3508 and info["pages"] == 1
    assert [c["id"] for c in info["cards"]] == [card["id"]]
    img = client.get(f"/api/uploads/{card['upload_id']}/pages/1/image")
    assert img.headers["content-type"] == "image/jpeg"

    # the four slots used by make_samples.a4_page (cards are ~1100 x 680 incl. rotation margin)
    boxes = [[[x, y], [x + 1110, y], [x + 1110, y + 690], [x, y + 690]]
             for x, y in ((140, 190), (1290, 190), (140, 1090), (1290, 1090))]
    r = client.post(f"/api/uploads/{card['upload_id']}/pages/1/recut", json={"keep": [], "boxes": boxes})
    assert r.status_code == 200 and len(r.json()["created"]) == 4
    rev = client.get("/api/review").json()
    assert rev["count"] == 4
    got = {c["parsed"]["name"] or c["parsed"]["name_en"] for c in rev["cards"]}
    assert {"王小明", "林佳穎", "Emily Chen"} <= got
    # keeping one box and dropping the rest
    keep = rev["cards"][0]["id"]
    r = client.post(f"/api/uploads/{card['upload_id']}/pages/1/recut", json={"keep": [keep], "boxes": []})
    assert r.status_code == 200
    assert [c["id"] for c in client.get("/api/review").json()["cards"]] == [keep]
    uid = card["upload_id"]
    bad = [
        {"boxes": [[[0, 0], [1, 1]]]},                                    # not 4 corners
        {"boxes": [[[5, 5], [7, 5], [7, 7], [5, 7]]]},                    # tiny
        {"boxes": [[[100, 100]] * 4]},                                    # zero area
        {"boxes": [[[0, 0], [100, 100], [200, 200], [300, 300]]]},        # collinear
        {"boxes": [[[5e9, 5e9], [6e9, 5e9], [6e9, 6e9], [5e9, 6e9]]]},    # off the page
        {"keep": [99999], "boxes": []},                                   # nothing valid to do
        {},
    ]
    for body in bad:
        assert client.post(f"/api/uploads/{uid}/pages/1/recut", json=body).status_code == 400, body
    r = client.post(f"/api/uploads/{uid}/pages/1/recut",
                    content=b'{"boxes": [[[NaN, 0], [10, 0], [10, 10], [0, 10]]]}',
                    headers={"Content-Type": "application/json"})
    assert r.status_code in (400, 422)
    assert [c["id"] for c in client.get("/api/review").json()["cards"]] == [keep]  # nothing changed
    assert client.get(f"/api/uploads/{uid}/pages/9").status_code == 404


def test_recut_keeps_cards_without_box_and_refuses_while_processing(client):
    _upload(client, "card_c.png")
    card = client.get("/api/review").json()["cards"][0]
    from app import db

    with db.tx() as conn:  # a card stored before boxes were recorded
        conn.execute("UPDATE cards SET quad='[]' WHERE id=?", (card["id"],))
    box = [[[100, 100], [900, 100], [900, 560], [100, 560]]]
    r = client.post(f"/api/uploads/{card['upload_id']}/pages/1/recut", json={"keep": [], "boxes": box})
    assert r.status_code == 200
    ids = {c["id"] for c in client.get("/api/review").json()["cards"]}
    assert card["id"] in ids and len(ids) == 2  # the old one is still there, plus the new one
    with db.tx() as conn:
        conn.execute("UPDATE uploads SET status='processing' WHERE id=?", (card["upload_id"],))
    r = client.post(f"/api/uploads/{card['upload_id']}/pages/1/recut", json={"boxes": box})
    assert r.status_code == 409
