"""Two-sided cards: pairing the sides (sides.py) and reviewing a pair as one card."""
from __future__ import annotations

import json
import sqlite3

import pytest

from app import sides

W, H = 2480, 3505          # A4 at 300 dpi, as the office scanner makes it
CW, CH = 1080, 680         # one card in a sleeve pocket


def quad(cx, cy):
    return [[cx - CW / 2, cy - CH / 2], [cx + CW / 2, cy - CH / 2], [cx + CW / 2, cy + CH / 2], [cx - CW / 2, cy + CH / 2]]


def grid(rows=3):
    """Centres of a 2-column sleeve page."""
    return [(x, 350 + r * 690) for r in range(rows) for x in (870, 1940)]


def zh(name, email, mobile, company="宏達電子股份有限公司", office="(02) 2345-6789"):
    return {"name": name, "company": company, "title": "經理", "address": "台北市信義區松仁路100號",
            "emails": [email], "phones": [{"kind": "mobile", "number": mobile, "ext": ""},
                                          {"kind": "office", "number": office, "ext": ""}]}


def en(name, email, mobile, company="HTC Corporation", office="(02) 2345-6789"):
    return {"name_en": name, "company_en": company, "title_en": "Manager",
            "address_en": "100 Songren Rd., Xinyi Dist., Taipei", "emails": [email],
            "phones": [{"kind": "mobile", "number": mobile, "ext": ""},
                       {"kind": "office", "number": "+886-2-" + office[5:], "ext": ""}]}


LOGO = {"company_en": "HTC", "name_en": "Quietly Brilliant"}  # what the parser makes of a logo + slogan

# Chinese name, English name, e-mail, mobile, office line
PEOPLE = [("王小明", "Ming Wang", "ming.wang@htc.com", "0912-345-678", "(02) 2345-6701"),
          ("陳美玲", "Mei-Ling Chen", "meiling@acer.com", "0922-111-222", "(02) 2696-1234"),
          ("林志豪", "Chih-Hao Lin", "chlin@asus.com", "0933-222-333", "(02) 2894-3447"),
          ("張雅婷", "Ya-Ting Chang", "ytchang@tsmc.com", "0955-444-555", "(03) 563-6688"),
          ("黃建國", "Chien-Kuo Huang", "ckhuang@mtk.com", "0966-777-888", "(03) 567-0766"),
          ("吳佩珊", "Pei-Shan Wu", "psw@cht.com.tw", "0977-888-999", "(02) 2344-4820")]


def zhp(p, **kw):
    return zh(p[0], p[2], p[3], office=p[4], **kw)


def enp(p):
    return en(p[1], p[2], p[3], office=p[4])


def stranger(i):
    return zh(f"路人{i}", f"p{i}@foo{i}.com", f"098{i}-000-11{i}", company=f"路人{i}公司", office=f"(07) 33{i}-12{i}9")


def side(id_, page, x, y, parsed, status="pending", front_id=None):
    s = sides.Side(id=id_, page=page, status=status, front_id=front_id, parsed=parsed)
    s.x, s.y, s.long, s.short, s.page_w, s.page_h, s.placed = x, y, CW, CH, W, H, True
    return s


def two_pages(backs, shift=(90, -30)):
    """Page 1: fronts on the grid. Page 2: the given backs where each card lands when the
    sleeve page is turned over sideways (mirrored), plus a small shift of the whole page."""
    first = [side(i + 1, 1, x, y, zhp(p)) for i, ((x, y), p) in enumerate(zip(grid(), PEOPLE))]
    second = [side(100 + i, 2, W - x + shift[0], y + shift[1], b)
              for i, ((x, y), b) in enumerate(zip(grid(), backs)) if b is not None]
    return first, second


# ------------------------------------------------------------------ pairing

def test_mirrored_backs_are_paired_including_logo_and_blank_sides():
    backs = [enp(p) for p in PEOPLE]
    backs[1] = LOGO       # a back with only the logo
    backs[4] = None       # a blank back the detector did not even cut out
    first, second = two_pages(backs)
    links = set(sides.plan(first + second))
    assert links == {(1, 100), (2, 101), (3, 102), (4, 103), (6, 105)}


def test_pages_of_different_cards_are_not_paired():
    first, _ = two_pages([None] * 6)
    others = [side(200 + i, 2, W - x + 90, y - 30, stranger(i)) for i, (x, y) in enumerate(grid())]
    assert sides.plan(first + others) == []


def test_same_person_twice_is_not_enough_to_pair_a_page():
    """An old and a new card of one person on both pages, strangers everywhere else."""
    first, _ = two_pages([None] * 6)
    others = [side(200 + i, 2, W - x + 90, y - 30, stranger(i)) for i, (x, y) in enumerate(grid())]
    others[0].parsed = zhp(PEOPLE[0], company="新公司")
    assert sides.plan(first + others) == []


def test_two_colleagues_back_to_back_in_one_pocket_stay_apart():
    backs = [enp(p) for p in PEOPLE]
    # pocket 3 holds another htc.com colleague's card facing the other way
    first, second = two_pages(backs)
    first[2].parsed = zh("林志豪", "chlin@htc.com", "0933-222-333", office="(02) 2345-6702")
    second[2].parsed = en("Amy Tsai", "amy.tsai@htc.com", "0918-000-111", office="(02) 2345-6703")
    links = set(sides.plan(first + second))
    assert (3, 102) not in links and len(links) == 5


def test_side_with_the_details_leads_even_on_page_two():
    backs = [enp(p) for p in PEOPLE]
    first, second = two_pages(backs)
    first[0].parsed = LOGO                           # logo side scanned on page 1
    second[0].parsed = zhp(PEOPLE[0])
    assert (100, 1) in sides.plan(first + second)    # the page-2 card is the front


def test_turned_over_top_to_bottom_is_recognised():
    first = [side(i + 1, 1, x, y, zhp(p)) for i, ((x, y), p) in enumerate(zip(grid(), PEOPLE))]
    second = [side(100 + i, 2, x + 40, H - y - 60, enp(p))
              for i, ((x, y), p) in enumerate(zip(grid(), PEOPLE))]
    assert len(sides.plan(first + second)) == 6


def test_split_pair_and_confirmed_cards_are_left_alone():
    first, second = two_pages([enp(p) for p in PEOPLE])
    second[0].front_id = 0             # a person said: not the back of card 1
    first[1].status = "confirmed"      # already confirmed on its own
    links = set(sides.plan(first + second))
    assert (1, 100) not in links and (2, 101) not in links and len(links) == 4


def test_ocr_damaged_emails_still_count_as_the_same():
    assert sides._same_email("lijane@kcg.gov.tw", "ane@kcg.gov.tw")              # smudged start
    assert sides._same_email("claire@thu.edu.tw", "claire@thu.edu")              # cut short
    assert sides._same_email("sulijen@ncu.edu.tw", "sulijen@nuc.edu")            # letters swapped
    assert sides._same_email("raymond@sampo.com.tw", "rymond@sampo.com.tw")      # one letter lost
    assert not sides._same_email("wang.sean@kbro.com.tw", "chen.chipin@kbro.com.tw")
    assert not sides._same_email("claire@minimgroup.com", "claire@thu.edu.tw")
    ev = sides.evidence(zh("甲", "wang.sean@kbro.com.tw", "0911-000-000", office="(02) 6611-2085"),
                        en("B", "chen.chipin@kbro.com.tw", "0922-000-000", office="(02) 6611-2091"))
    assert ev.conflict and not ev.support
    # different people with free mail addresses: not a contradiction (backs often carry a company address)
    assert not sides.evidence({"emails": ["a1234@gmail.com"]}, {"emails": ["office.x@gmail.com"]}).conflict


# ------------------------------------------------------------------ combining

def test_combine_takes_the_english_side_for_english_fields():
    front = zhp(PEOPLE[0])
    front["name_en"] = "Quietly Brilliant"            # slogan misread as a name on the front
    back = enp(PEOPLE[0])
    back["phones"][0]["number"] = "+886 912 345 678"
    out = sides.combine(front, back, "王小明 宏達電子股份有限公司 經理 台北市信義區", "Ming Wang HTC Corporation Manager Taipei")
    assert out["name"] == "王小明" and out["company"] == "宏達電子股份有限公司"
    assert out["name_en"] == "Ming Wang" and out["company_en"] == "HTC Corporation" and out["title_en"] == "Manager"
    assert out["address_en"].startswith("100 Songren")
    assert len(out["phones"]) == 2                     # +886 912... and 0912-... are one number, so is the office
    assert out["emails"] == ["ming.wang@htc.com"]


def test_combine_with_a_logo_back_only_fills_gaps():
    front = {"name_en": "Claire Wei", "title_en": "Founder & CEO", "emails": ["claire@minimgroup.com"]}
    back = {"name_en": "Empower Your Business", "company_en": "Minim Consulting", "website": "www.minimgroup.com"}
    out = sides.combine(front, back)
    assert out["name_en"] == "Claire Wei"
    assert out["company_en"] == "Minim Consulting" and out["website"] == "www.minimgroup.com"


# ------------------------------------------------------------------ review flow

def _add_upload(conn, status="done", filename="duplex.pdf"):
    cur = conn.execute("INSERT INTO uploads(filename, sha256, stored_path, status, created_at) VALUES (?,?,?,?,?)",
                       (filename, filename, "", status, "2026-12-04T10:00:00"))
    return cur.lastrowid


def _add_card(conn, upload_id, page, idx, x, y, parsed, text=""):
    from app import config, ingest
    import numpy as np

    cur = conn.execute(
        "INSERT INTO cards(upload_id, page, idx, image_path, ocr_text, parsed, quad, page_w, page_h, created_at)"
        " VALUES (?,?,?,?,?,?,?,?,?,?)",
        (upload_id, page, idx, "", text, json.dumps(parsed, ensure_ascii=False), json.dumps(quad(x, y)), W, H,
         "2026-12-04T10:00:00"))
    path = config.CARD_DIR / f"{cur.lastrowid}.jpg"
    ingest.imwrite(path, np.full((60, 100, 3), 255 if page == 1 else 128, np.uint8))
    conn.execute("UPDATE cards SET image_path=? WHERE id=?", (config.stored_path(path), cur.lastrowid))
    return cur.lastrowid


def _scan(conn, status="done", backs=None):
    """A two-page scan of three people: page 2 has their English sides, mirrored."""
    uid = _add_upload(conn, status)
    fronts, backs_ids = [], []
    backs = backs or [enp(p) for p in PEOPLE[:3]]
    for k, ((x, y), p) in enumerate(zip(grid(2), PEOPLE[:3]), start=1):
        fronts.append(_add_card(conn, uid, 1, k, x, y, zhp(p), f"{p[0]} 宏達電子 經理 台北市"))
    for k, ((x, y), b) in enumerate(zip(grid(2), backs), start=1):
        backs_ids.append(_add_card(conn, uid, 2, k, W - x + 60, y + 20, b, json.dumps(b, ensure_ascii=False)))
    return uid, fronts, backs_ids


@pytest.fixture()
def conn(client):
    from app import db

    c = db.connect()
    yield c
    c.close()


def test_pair_is_one_review_item_and_one_contact(client, conn):
    uid, fronts, backs = _scan(conn, backs=[enp(p) for p in PEOPLE[:2]] + [LOGO])
    assert sides.pair_upload(conn, uid) == 3
    conn.commit()
    rev = client.get("/api/review").json()
    assert rev["count"] == 3 and [c["id"] for c in rev["cards"]] == fronts
    first = rev["cards"][0]
    assert first["back"]["id"] == backs[0] and first["back"]["useful"] and not first["back"]["look"]
    assert first["parsed"]["name"] == "王小明" and first["parsed"]["name_en"] == "Ming Wang"
    assert rev["cards"][2]["back"]["useful"] is False

    cid = client.post(f"/api/cards/{fronts[0]}/confirm", json={"mode": "new", "fields": first["parsed"]}).json()["contact_id"]
    data = client.get(f"/api/contacts/{cid}").json()
    assert [k["id"] for k in data["cards"]] == [fronts[0], backs[0]]          # front first, then its back
    assert data["contact"]["name_en"] == "Ming Wang" and data["contact"]["company_en"] == "HTC Corporation"
    found = client.get("/api/contacts?q=Ming").json()["results"]
    assert found[0]["card_id"] == fronts[0]                                     # the thumbnail is the front
    assert client.get("/api/review").json()["count"] == 2

    # a logo back adds no fields, but its image and text go with the contact
    cid3 = client.post(f"/api/cards/{fronts[2]}/confirm", json={"mode": "new"}).json()["contact_id"]
    assert client.get(f"/api/contacts/{cid3}").json()["contact"]["name_en"] == ""
    assert [c["id"] for c in client.get("/api/contacts?q=Brilliant").json()["results"]] == [cid3]


def test_discarding_a_pair_discards_both_sides(client, conn):
    uid, fronts, backs = _scan(conn)
    sides.pair_upload(conn, uid)
    conn.commit()
    assert client.post(f"/api/cards/{fronts[1]}/discard").status_code == 200
    states = dict(conn.execute("SELECT id, status FROM cards WHERE id IN (?,?)", (fronts[1], backs[1])).fetchall())
    assert set(states.values()) == {"discarded"}


def test_split_pair_becomes_two_items_and_stays_split(client, conn):
    uid, fronts, backs = _scan(conn)
    sides.pair_upload(conn, uid)
    conn.commit()
    r = client.post(f"/api/cards/{backs[2]}/unpair").json()
    assert [c["id"] for c in r["cards"]] == [fronts[2], backs[2]]
    assert "back" not in r["cards"][0] and r["cards"][0]["parsed"]["name"] == "林志豪"
    assert sides.pair_upload(conn, uid) == 0                                    # never paired again
    assert backs[2] in {c["id"] for c in client.get("/api/review").json()["cards"]}
    assert client.post(f"/api/cards/{backs[2]}/unpair").status_code == 409


def test_rotating_the_back_answers_with_the_whole_pair(client, conn):
    uid, fronts, backs = _scan(conn)
    sides.pair_upload(conn, uid)
    conn.commit()
    r = client.post(f"/api/cards/{backs[0]}/rotate?clockwise=true")
    assert r.status_code == 200
    card = r.json()["card"]
    assert card["id"] == fronts[0] and card["back"]["id"] == backs[0]


def test_cards_of_a_file_still_being_read_are_not_shown_yet(client, conn):
    _add_upload(conn)  # an unrelated finished file
    uid = _add_upload(conn, status="processing")
    _add_card(conn, uid, 1, 1, 870, 350, zhp(PEOPLE[0]))
    conn.commit()
    assert client.get("/api/review").json()["count"] == 0
    conn.execute("UPDATE uploads SET status='done' WHERE id=?", (uid,))
    conn.commit()
    assert client.get("/api/review").json()["count"] == 1


def test_bulk_confirm_skips_logo_only_cards_and_doubtful_pairs(client, conn):
    uid = _add_upload(conn)
    _add_card(conn, uid, 1, 1, 870, 350, {"company_en": "Minim Consulting", "website": "www.minimgroup.com"})
    uid2, fronts, backs = _scan(conn)
    sides.pair_upload(conn, uid2)
    # pocket 2 turns out to hold someone else's card from another company
    other = {"name_en": "Other Person", "emails": ["other@else.com"],
             "phones": [{"kind": "mobile", "number": "0988-000-111", "ext": ""}]}
    conn.execute("UPDATE cards SET parsed=? WHERE id=?", (json.dumps(other), backs[1]))
    conn.commit()
    res = client.post("/api/review/confirm-all").json()
    assert res == {"new": 2, "merged": 0, "left": 2}
    confirmed = {r[0] for r in conn.execute("SELECT id FROM cards WHERE status='confirmed'")}
    assert confirmed == {fronts[0], backs[0], fronts[2], backs[2]}


def test_existing_database_gets_its_pairs_when_upgraded(tmp_path, monkeypatch):
    """A database from before this change (no front_id column) is paired on the next start."""
    from conftest import use_data_dir
    from app import db

    use_data_dir(monkeypatch, tmp_path / "data")
    db.init_db()
    conn = db.connect()
    uid, fronts, backs = _scan(conn)
    conn.commit()
    # turn it back into an old database: drop the column
    conn.execute("DROP INDEX ix_cards_front")
    conn.execute("ALTER TABLE cards DROP COLUMN front_id")
    conn.commit()
    conn.close()
    db.init_db()
    conn = db.connect()
    got = dict(conn.execute("SELECT id, front_id FROM cards WHERE front_id IS NOT NULL").fetchall())
    conn.close()
    assert got == dict(zip(backs, fronts))


def test_recut_pairs_new_cards_again(client, conn, monkeypatch):
    """Card 1 on page 1 is re-cut: the new card is paired with the back card 1 had."""
    import numpy as np

    from app import ingest, review
    from app.parser import Line

    uid, fronts, backs = _scan(conn)
    sides.pair_upload(conn, uid)
    conn.commit()

    def read(crop, q, page_img, p, i):  # no OCR in this test: the re-cut card reads as card 1
        return ingest.CardImage(image=np.full((60, 100, 3), 200, np.uint8), page=p, index=i,
                                lines=[Line("王小明", 0, 0, 50, 10), Line("ming.wang@htc.com", 0, 20, 90, 10),
                                       Line("0912-345-678", 0, 40, 80, 10)],
                                quad=np.asarray(q).round(1).tolist(), page_size=(W, H))

    monkeypatch.setattr(ingest, "card_from_crop", read)
    x, y = grid(2)[0]
    made = review.recut(conn, uid, 1, np.full((H, W, 3), 255, np.uint8), keep=fronts[1:], boxes=[quad(x, y)])
    conn.commit()
    assert conn.execute("SELECT front_id FROM cards WHERE id=?", (backs[0],)).fetchone()[0] == made[0]
    items = client.get("/api/review").json()["cards"]
    assert [c["id"] for c in items] == fronts[1:] + made
    assert all("back" in c for c in items)


def test_sqlite_supports_drop_column():
    """The upgrade test above needs SQLite 3.35+."""
    assert sqlite3.sqlite_version_info >= (3, 35, 0)


def test_a_back_cannot_be_confirmed_on_its_own_while_its_front_waits(client, conn):
    uid, fronts, backs = _scan(conn)
    sides.pair_upload(conn, uid)
    conn.commit()
    r = client.post(f"/api/cards/{backs[0]}/confirm", json={"mode": "new"})
    assert r.status_code == 409


def test_one_damaged_upload_does_not_stop_the_others_from_pairing(client, conn):
    bad = _add_upload(conn)
    _add_card(conn, bad, 1, 1, 870, 350, {})
    conn.execute("UPDATE cards SET quad='not json' WHERE upload_id=?", (bad,))
    uid, fronts, backs = _scan(conn)
    assert sides.pair_all(conn) == 3
