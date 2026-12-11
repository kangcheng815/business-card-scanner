"""Review queue: every new card waits here until someone confirms it as a new contact,
merges it into an existing one (new job / updated card) or discards it.

The two sides of a card scanned on both sides are one item (sides.py): the back's details
are added to the form, and confirming or discarding the item takes both sides along."""
from __future__ import annotations

import json

import cv2
import numpy as np

from . import config, contacts, db, ingest, sides
from .parser import parse_card
from .worker import lines_json, store_card

# What the review list shows: pending cards of finished files (a file still being read may
# get the other sides of its cards on its next page), backs only through their front.
VISIBLE = ("c.status='pending' AND u.status NOT IN ('queued','processing')"
           " AND NOT EXISTS (SELECT 1 FROM cards f WHERE f.id=c.front_id AND f.status='pending')")


def card_dict(row) -> dict:
    d = dict(row)
    d["parsed"] = json.loads(d["parsed"] or "{}")
    d["quad"] = json.loads(d.get("quad") or "[]")
    d.pop("ocr_lines", None)
    d.pop("image_path", None)
    return d


def _backs(conn, card_id: int) -> list:
    return conn.execute("SELECT * FROM cards WHERE front_id=? AND status='pending' ORDER BY id",
                        (card_id,)).fetchall()


def _fields(row, backs) -> dict:
    """The card's parsed fields with what its back side adds."""
    parsed = json.loads(row["parsed"] or "{}")
    for b in backs:
        parsed = sides.combine(parsed, json.loads(b["parsed"] or "{}"), row["ocr_text"], b["ocr_text"])
    return parsed


def item(conn, row) -> dict:
    """One entry of the review list: a card, with its back side if it has one."""
    d = card_dict(row)
    backs = _backs(conn, row["id"])
    if backs:
        b = backs[0]
        bp = json.loads(b["parsed"] or "{}")
        d["back"] = {"id": b["id"], "page": b["page"], "idx": b["idx"], "ocr_text": b["ocr_text"],
                     "useful": sides.useful(bp), "look": sides.needs_look(d["parsed"], bp)}
        d["parsed"] = _fields(row, backs)
    # matches are computed now, not at OCR time, so a card confirmed a minute ago
    # (e.g. an older card of the same person) is already a candidate for this one
    d["matches"] = contacts.find_matches(conn, d["parsed"])
    return d


def item_for(conn, card_id: int) -> dict:
    """The review entry a card belongs to (its front's, for a back side)."""
    row = conn.execute("SELECT c.*, u.filename, u.source FROM cards c JOIN uploads u ON u.id=c.upload_id"
                       " WHERE c.id=?", (card_id,)).fetchone()
    if row is None:
        raise KeyError(card_id)
    if row["front_id"]:
        front = conn.execute("SELECT c.*, u.filename, u.source FROM cards c JOIN uploads u ON u.id=c.upload_id"
                             " WHERE c.id=? AND c.status='pending'", (row["front_id"],)).fetchone()
        row = front or row
    return item(conn, row)


def pending(conn, limit: int = 100) -> list[dict]:
    rows = conn.execute(
        "SELECT c.*, u.filename, u.source FROM cards c JOIN uploads u ON u.id=c.upload_id"
        f" WHERE {VISIBLE} ORDER BY c.id LIMIT ?",
        (limit,),
    ).fetchall()
    return [item(conn, r) for r in rows]


def pending_count(conn) -> int:
    return conn.execute(f"SELECT COUNT(*) FROM cards c JOIN uploads u ON u.id=c.upload_id WHERE {VISIBLE}").fetchone()[0]


def _get_pending(conn, card_id: int):
    row = conn.execute("SELECT * FROM cards WHERE id=?", (card_id,)).fetchone()
    if row is None:
        raise KeyError(card_id)
    if row["status"] != "pending":
        raise ValueError("這張名片已經處理過了")
    return row


def _mark(conn, card_id, status, cid, user_id, parsed=None):
    sets = "status=?, contact_id=?, reviewed_at=?, reviewed_by=?"
    args = [status, cid, db.now(), user_id]
    if parsed is not None:
        sets += ", parsed=?"
        args.append(json.dumps(parsed, ensure_ascii=False))
    # only a still-pending card can be claimed: two people confirming the same card
    # at once -> the second one gets "already handled" instead of a duplicate contact
    cur = conn.execute(f"UPDATE cards SET {sets} WHERE id=? AND status='pending'", args + [card_id])
    if cur.rowcount != 1:
        raise ValueError("這張名片已經處理過了")


def confirm(conn, card_id: int, user_id: int | None, mode: str, contact_id: int | None = None,
            fields: dict | None = None, apply: list[str] | None = None) -> int:
    """mode 'new' creates a contact; mode 'merge' updates ``contact_id`` with this card.
    ``fields`` are the (possibly hand-corrected) values from the review form; their ``extra``
    (text the parser could not place, shown to the reviewer) is kept in the note."""
    row = _get_pending(conn, card_id)
    if row["front_id"] and conn.execute("SELECT 1 FROM cards WHERE id=? AND status='pending'", (row["front_id"],)).fetchone():
        # a page opened before the pairing still shows this back on its own
        raise ValueError("這張已經和正面配成一組，請重新整理頁面，在正面那筆確認")
    backs = _backs(conn, card_id)
    parsed = contacts.normalize_input(fields if fields is not None else _fields(row, backs))
    extra = str((fields or {}).get("extra") or "").strip()
    if mode == "new":
        _mark(conn, card_id, "confirmed", None, user_id, parsed)
        if extra:
            parsed["note"] = "\n".join(x for x in (parsed["note"], extra) if x)
        cid = contacts.create_contact(conn, parsed, user_id, card_id)
        conn.execute("UPDATE cards SET contact_id=? WHERE id=?", (cid, card_id))
    elif mode == "merge":
        target = contacts.get_contact(conn, contact_id) if contact_id else None
        if not target or target["deleted"]:
            raise KeyError(contact_id)
        _mark(conn, card_id, "confirmed", contact_id, user_id, parsed)
        contacts.merge_into(conn, contact_id, parsed, apply, user_id, card_id, extra_note=extra)
        cid = contact_id
    else:
        raise ValueError(f"unknown mode {mode}")
    for b in backs:  # the back side's image and text go to the same contact
        _mark(conn, b["id"], "confirmed", cid, user_id)
    contacts.refresh_index(conn, cid)
    return cid


def discard(conn, card_id: int, user_id: int | None) -> None:
    _get_pending(conn, card_id)
    _mark(conn, card_id, "discarded", None, user_id)
    for b in _backs(conn, card_id):
        _mark(conn, b["id"], "discarded", None, user_id)


def unpair(conn, back_id: int) -> int:
    """A person says these two are not the same card: the back becomes a card of its own
    (and is never paired again). Returns the former front's id."""
    row = conn.execute("SELECT id, status, front_id FROM cards WHERE id=?", (back_id,)).fetchone()
    if row is None:
        raise KeyError(back_id)
    if row["status"] != "pending" or not row["front_id"]:
        raise ValueError("這張已經不是待確認的背面了")
    conn.execute("UPDATE cards SET front_id=0 WHERE id=?", (back_id,))
    return row["front_id"]


def _has_content(p: dict) -> bool:
    """Something to call the contact by, and a way to reach them: a card, not a logo or a slogan."""
    named = any(p.get(k) for k in ("name", "name_en", "company", "company_en"))
    return bool(named and (p.get("emails") or p.get("phones")))


def confirm_all(conn, user_id: int | None) -> dict:
    """Bulk-confirm the obvious ones: strong match -> merge, no match at all -> new contact.
    Weak matches (same name only), cards without a phone or e-mail (a logo, a slogan) and
    pairs whose sides name two people with nothing in common are left for a person."""
    done = {"new": 0, "merged": 0, "left": 0}
    rows = conn.execute("SELECT c.* FROM cards c JOIN uploads u ON u.id=c.upload_id"
                        f" WHERE {VISIBLE} ORDER BY c.id").fetchall()
    for row in rows:
        backs = _backs(conn, row["id"])
        parsed = _fields(row, backs)
        own = json.loads(row["parsed"] or "{}")
        if not _has_content(parsed) or any(sides.needs_look(own, json.loads(b["parsed"] or "{}")) for b in backs):
            done["left"] += 1
            continue
        matches = contacts.find_matches(conn, parsed)
        try:
            if matches and matches[0]["strong"]:
                confirm(conn, row["id"], user_id, "merge", matches[0]["contact_id"])
                done["merged"] += 1
            elif not matches:
                confirm(conn, row["id"], user_id, "new")
                done["new"] += 1
            else:
                done["left"] += 1
        except ValueError:  # someone else handled this card meanwhile
            continue
    return done


def card_image_path(conn, card_id: int) -> str:
    row = conn.execute("SELECT image_path FROM cards WHERE id=?", (card_id,)).fetchone()
    if not row:
        raise KeyError(card_id)
    return row["image_path"]


def rotate(conn, card_id: int, clockwise: bool = True) -> dict:
    """Rotate a pending card 90 degrees and OCR it again (for cards the auto-rotation got wrong)."""
    row = _get_pending(conn, card_id)
    path = config.data_file(row["image_path"])
    if path is None or not path.exists():
        raise ValueError("找不到這張名片的圖檔")
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    img = np.ascontiguousarray(np.rot90(img, -1 if clockwise else 1))
    lines = ingest.read_card(img)
    parsed = parse_card(lines)
    ingest.imwrite(path, img)
    _store_reading(conn, card_id, lines, parsed)
    return parsed


def _filed(conn, card_id: int):
    row = conn.execute("SELECT * FROM cards WHERE id=?", (card_id,)).fetchone()
    if row is None:
        raise KeyError(card_id)
    if row["status"] != "confirmed" or not row["contact_id"]:
        raise ValueError("這張名片還沒存進聯絡人")
    return row


def turn_filed(conn, card_id: int, clockwise: bool = True) -> None:
    """Rotate a card already filed under a contact. Its text is read again (it is searchable);
    the contact's fields stay as they are."""
    row = _filed(conn, card_id)
    path = config.data_file(row["image_path"])
    if path is None or not path.exists():
        raise ValueError("找不到這張名片的圖檔")
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    img = np.ascontiguousarray(np.rot90(img, -1 if clockwise else 1))
    lines = ingest.read_card(img)
    ingest.imwrite(path, img)
    conn.execute("UPDATE cards SET ocr_text=?, ocr_lines=? WHERE id=?",
                 ("\n".join(l.text for l in lines), lines_json(lines), card_id))
    contacts.refresh_index(conn, row["contact_id"])


def split_off(conn, card_id: int, user_id: int | None = None) -> dict:
    """A card merged into the wrong contact becomes a contact of its own (with its back side,
    or on its own when it is a back). What its merge changed on the old contact is put back.
    Returns {"id": new contact, "from": old contact, "kept": fields not put back}."""
    row = _filed(conn, card_id)
    old = row["contact_id"]
    if row["front_id"] and row["front_id"] > 0:  # a back side, wrongly paired: it stands alone now
        moving, backs = [card_id], []
    else:
        backs = conn.execute("SELECT * FROM cards WHERE front_id=? AND contact_id=? AND status='confirmed'",
                             (card_id, old)).fetchall()
        moving = [card_id] + [b["id"] for b in backs]
    left = conn.execute(f"SELECT COUNT(*) FROM cards WHERE contact_id=? AND status='confirmed'"
                        f" AND id NOT IN ({','.join('?' * len(moving))})", [old, *moving]).fetchone()[0]
    merged = conn.execute("SELECT 1 FROM history WHERE contact_id=? AND card_id=? AND action='merge'",
                          (old, card_id)).fetchone()
    if not left and not merged:  # the card this contact was made from, and its only one
        raise ValueError("這位聯絡人就是用這張名片建立的，拆開就什麼都不剩；要改資料請直接編輯")
    fields = _fields(row, backs)  # what was confirmed for this card, with its back side
    _, kept = contacts.undo_card_merge(conn, old, card_id, user_id)
    new = contacts.create_contact(conn, fields, user_id, card_id)
    conn.execute(f"UPDATE cards SET contact_id=? WHERE id IN ({','.join('?' * len(moving))})", [new, *moving])
    if len(moving) == 1 and row["front_id"] and row["front_id"] > 0:
        conn.execute("UPDATE cards SET front_id=0 WHERE id=?", (card_id,))  # 0: split by a person, never re-paired
    contacts.refresh_index(conn, old)
    contacts.refresh_index(conn, new)
    return {"id": new, "from": old, "kept": kept}


def _store_reading(conn, card_id: int, lines, parsed: dict) -> None:
    conn.execute(
        "UPDATE cards SET ocr_text=?, ocr_lines=?, parsed=? WHERE id=?",
        ("\n".join(l.text for l in lines), lines_json(lines), json.dumps(parsed, ensure_ascii=False), card_id),
    )


def reread_japanese(log=print) -> list[int]:
    """Read again the pending cards that Windows OCR read before it handed Japanese cards to
    RapidOCR (ingest.japanese_reading); returns the ids whose reading changed. The uploads
    concerned are paired again, since a better reading can show which cards are two sides of one."""
    conn = db.connect()
    try:
        rows = conn.execute("SELECT id, upload_id, image_path, ocr_text FROM cards WHERE status='pending'").fetchall()
    finally:
        conn.close()
    changed, uploads = [], set()
    for r in rows:
        old = r["ocr_text"] or ""
        # kana in the text: already read by RapidOCR (Windows OCR never returns kana)
        if not ingest.looks_japanese(old) or ingest.kana_count(old) >= ingest.JA_MIN_KANA:
            continue
        path = config.data_file(r["image_path"])
        if path is None or not path.exists():
            continue
        try:
            img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
            lines = ingest.japanese_reading(img, [ingest.Line(old)]) if img is not None else None
        except Exception as e:  # one unreadable card must not stop the others
            log(f"card {r['id']}: not read again ({type(e).__name__}: {e})")
            continue
        if not lines:
            continue
        parsed = json.dumps(parse_card(lines), ensure_ascii=False)
        with db.tx() as conn:
            cur = conn.execute(  # only while still pending: the server may confirm it meanwhile
                "UPDATE cards SET ocr_text=?, ocr_lines=?, parsed=? WHERE id=? AND status='pending'",
                ("\n".join(l.text for l in lines), lines_json(lines), parsed, r["id"]))
        if not cur.rowcount:
            continue
        changed.append(r["id"])
        uploads.add(r["upload_id"])
        log(f"card {r['id']}: read again as Japanese")
    for uid in sorted(uploads):
        with db.tx() as conn:
            n = sides.pair_upload(conn, uid)
        if n:
            log(f"upload {uid}: {n} more front/back pairs")
    return changed


# ------------------------------------------------------------- manual re-cut

def page_cards(conn, upload_id: int, page: int) -> list[dict]:
    """Cards cut from one page, with their corners, for the re-cut screen."""
    rows = conn.execute(
        "SELECT id, status, quad, parsed FROM cards WHERE upload_id=? AND page=? AND status<>'discarded' ORDER BY idx",
        (upload_id, page),
    ).fetchall()
    out = []
    for r in rows:
        p = json.loads(r["parsed"] or "{}")
        out.append({"id": r["id"], "status": r["status"], "quad": json.loads(r["quad"] or "[]"),
                    "label": p.get("name") or p.get("name_en") or p.get("company") or p.get("company_en") or ""})
    return out


def clean_box(box, page_w: int, page_h: int) -> list[list[float]]:
    """A box drawn on the re-cut screen: 4 finite corners, clipped to the page, big enough to be a card."""
    try:
        pts = np.asarray(box, dtype=float).reshape(4, 2)
    except (ValueError, TypeError):
        raise ValueError("框的格式不對（需要 4 個角）")
    if not np.isfinite(pts).all():
        raise ValueError("框的座標不正確")
    pts[:, 0] = pts[:, 0].clip(0, page_w - 1)
    pts[:, 1] = pts[:, 1].clip(0, page_h - 1)
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    (ax, ay), (bx, by) = pts[1] - pts[0], pts[3] - pts[0]
    area = abs(float(ax * by - ay * bx))  # parallelogram estimate
    if x1 - x0 < 20 or y1 - y0 < 20 or area < 0.001 * page_w * page_h:
        raise ValueError("框太小（或不在頁面內），請框住整張名片")
    return pts.round(1).tolist()


def recut(conn, upload_id: int, page: int, page_img, keep: list[int], boxes: list) -> list[int]:
    """Replace the pending cards of a page with the boxes a person drew.

    Pending cards listed in ``keep`` stay untouched (no new OCR); confirmed cards are never
    touched, and neither are pending cards from before boxes were recorded (the screen cannot
    show them, so it cannot mean to remove them). OCR of the new boxes happens before anything
    is written, so the database is not held while it runs."""
    pending_rows = conn.execute(
        "SELECT id, quad FROM cards WHERE upload_id=? AND page=? AND status='pending'", (upload_id, page)
    ).fetchall()
    keep_ids = set(keep) & {r["id"] for r in pending_rows}
    if not boxes and not keep_ids:
        raise ValueError("沒有任何框。要放棄整頁的名片，請在待確認畫面按「捨棄」")
    cards = [ingest.card_from_crop(crop, quad, page_img, page, 0)
             for crop, quad in ingest.crop_quads(page_img, boxes)]
    base = conn.execute("SELECT COALESCE(MAX(idx), 0) FROM cards WHERE upload_id=? AND page=?",
                        (upload_id, page)).fetchone()[0]
    for r in pending_rows:
        has_box = len(json.loads(r["quad"] or "[]")) == 4
        if has_box and r["id"] not in keep_ids:
            conn.execute("UPDATE cards SET status='discarded', reviewed_at=? WHERE id=? AND status='pending'",
                         (db.now(), r["id"]))
    made = []
    for k, c in enumerate(cards, start=1):
        c.index = base + k
        made.append(store_card(conn, upload_id, c))
    n = conn.execute("SELECT COUNT(*) FROM cards WHERE upload_id=? AND status<>'discarded'", (upload_id,)).fetchone()[0]
    conn.execute("UPDATE uploads SET card_count=? WHERE id=?", (n, upload_id))
    sides.pair_upload(conn, upload_id)  # the new cards may be the other side of cards on the next / previous page
    return made
