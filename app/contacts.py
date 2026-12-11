"""Contacts: create / merge / edit with history, duplicate matching, search, export."""
from __future__ import annotations

import csv
import io
import json
import re
import sqlite3

from .db import now
from .normalize import looks_like_phone_query, phone_digits, search_norm
from .parser import SURNAMES_2

CONTACT_FIELDS = (
    "name", "name_en", "company", "company_en", "department", "title", "title_en",
    "address", "address_en", "website", "line_id", "tax_id", "note", "tags",
)
FIELD_LABELS = {
    "name": "姓名", "name_en": "英文姓名", "company": "公司", "company_en": "英文公司",
    "department": "部門", "title": "職稱", "title_en": "英文職稱", "address": "地址",
    "address_en": "英文地址", "website": "網站", "line_id": "LINE", "tax_id": "統編",
    "note": "備註", "tags": "標籤", "phones": "電話", "emails": "Email",
}
PHONE_KINDS = {"mobile": "手機", "office": "電話", "fax": "傳真", "other": "其他"}

# match weights: email / mobile / name+company identify a person; an office number alone
# does not (colleagues share switchboards) but adds weight; a bare name is only a hint.
KEY_WEIGHTS = {"email": 10, "mobile": 10, "name_company": 9, "name_en_company": 8, "phone": 3,
               "shared_email": 2, "name": 4, "name_en": 3}
KEY_REASONS = {
    "email": "Email 相同", "mobile": "手機相同", "name_company": "姓名＋公司相同",
    "name_en_company": "英文姓名＋公司相同", "phone": "電話相同", "shared_email": "公司共用信箱相同",
    "name": "姓名相同", "name_en": "英文姓名相同",
}
STRONG_MATCH = 8
# info@ / service@ / sales@ ... are shared by everyone at a company: a hint, never an identity
MAILBOX_WORDS = set(
    "info information service services cservice csservice sales contact contactus admin office hr "
    "recruit jobs job support marketing hello hi enquiry enquiries inquiry inquiries mail email "
    "webmaster cs customer customerservice account accounts accounting finance pr press media team "
    "general reception business bd order orders purchase purchasing noreply no-reply tw taiwan "
    "company corp official news newsletter biz help helpdesk it legal export import trade service-tw".split()
)


def is_shared_mailbox(email: str) -> bool:
    """info@, info.tw@, contact-us@, sales_tw@, service2@ ... (judged by the first word of the
    local part, so a personal david.sales@ is not caught)."""
    local = (email or "").split("@", 1)[0].lower()
    first = re.sub(r"\d+$", "", re.split(r"[._+\-]", local)[0])
    return local in MAILBOX_WORDS or first in MAILBOX_WORDS


# ------------------------------------------------------------------ helpers

def clean_phones(phones) -> list[dict]:
    out, seen = [], set()
    if not isinstance(phones, list):
        phones = []
    for p in phones:
        if isinstance(p, str):
            p = {"number": p}
        if not isinstance(p, dict):
            continue
        number = str(p.get("number") or "").strip()
        if not number:
            continue
        ext = str(p.get("ext") or "").strip()
        kind = p.get("kind") if p.get("kind") in PHONE_KINDS else ("mobile" if phone_digits(number).startswith("09") else "office")
        key = (phone_digits(number), ext)
        if key in seen:
            continue
        seen.add(key)
        out.append({"kind": kind, "number": number, "ext": ext})
    return out


def clean_emails(emails) -> list[str]:
    out = []
    if not isinstance(emails, list):
        emails = []
    for e in emails:
        e = str(e or "").strip().lower()
        if e and e not in out:
            out.append(e)
    return out


def normalize_input(data: dict) -> dict:
    c = {f: str(data.get(f) or "").strip() for f in CONTACT_FIELDS}
    c["phones"] = clean_phones(data.get("phones"))
    c["emails"] = clean_emails(data.get("emails"))
    return c


def row_to_contact(row: sqlite3.Row) -> dict:
    c = dict(row)
    c["phones"] = json.loads(c.get("phones") or "[]")
    c["emails"] = json.loads(c.get("emails") or "[]")
    c.pop("search_text", None)
    return c


def get_contact(conn, cid: int) -> dict | None:
    row = conn.execute("SELECT * FROM contacts WHERE id=?", (cid,)).fetchone()
    return row_to_contact(row) if row else None


def _keys_for(c: dict) -> list[tuple[str, str]]:
    keys = []
    for e in c.get("emails") or []:
        keys.append(("shared_email" if is_shared_mailbox(e) else "email", e.lower()))
    for p in c.get("phones") or []:
        d = phone_digits(p.get("number"))
        if len(d) < 8:
            continue
        if p.get("kind") == "mobile" or d.startswith("09"):
            keys.append(("mobile", d))
        elif p.get("kind") != "fax":
            keys.append(("phone", d + (f"#{p['ext']}" if p.get("ext") else "")))
    name, name_en = search_norm(c.get("name")), search_norm(c.get("name_en"))
    comp, comp_en = search_norm(c.get("company")), search_norm(c.get("company_en"))
    if name:
        keys.append(("name", name))
        if comp:
            keys.append(("name_company", f"{name}|{comp}"))
    if name_en:
        keys.append(("name_en", name_en))
        if comp_en:
            keys.append(("name_en_company", f"{name_en}|{comp_en}"))
        if comp:
            keys.append(("name_en_company", f"{name_en}|{comp}"))
    return list(dict.fromkeys(keys))


def refresh_index(conn, cid: int) -> None:
    c = get_contact(conn, cid)
    if not c:
        return
    conn.execute("DELETE FROM contact_keys WHERE contact_id=?", (cid,))
    conn.executemany(
        "INSERT INTO contact_keys(contact_id, kind, value) VALUES (?,?,?)",
        [(cid, k, v) for k, v in _keys_for(c)],
    )
    parts = [c[f] for f in CONTACT_FIELDS]
    parts += c["emails"]
    for p in c["phones"]:
        parts += [p["number"], phone_digits(p["number"])]
    # raw OCR of every card, so text the parser misplaced is still findable
    parts += [r[0] for r in conn.execute("SELECT ocr_text FROM cards WHERE contact_id=? AND status='confirmed'", (cid,))]
    # previous companies / titles stay searchable after a job change (not what a card split off
    # took away: that never was this person's)
    for (ch,) in conn.execute("SELECT changes FROM history WHERE contact_id=? AND action<>'split'", (cid,)):
        for old_new in json.loads(ch).values():
            if isinstance(old_new, list) and old_new and isinstance(old_new[0], str):
                parts.append(old_new[0])
    conn.execute("UPDATE contacts SET search_text=? WHERE id=?", (search_norm("\n".join(p for p in parts if p)), cid))


def _log(conn, cid, user_id, action, changes, card_id=None):
    conn.execute(
        "INSERT INTO history(contact_id, user_id, card_id, action, changes, at) VALUES (?,?,?,?,?,?)",
        (cid, user_id, card_id, action, json.dumps(changes, ensure_ascii=False), now()),
    )


# ------------------------------------------------------- create / edit / merge

def create_contact(conn, data: dict, user_id: int | None, card_id: int | None = None) -> int:
    c = normalize_input(data)
    ts = now()
    cur = conn.execute(
        f"INSERT INTO contacts({','.join(CONTACT_FIELDS)}, phones, emails, created_at, updated_at, created_by, updated_by)"
        f" VALUES ({','.join('?' * len(CONTACT_FIELDS))}, ?, ?, ?, ?, ?, ?)",
        [c[f] for f in CONTACT_FIELDS]
        + [json.dumps(c["phones"], ensure_ascii=False), json.dumps(c["emails"]), ts, ts, user_id, user_id],
    )
    cid = cur.lastrowid
    _log(conn, cid, user_id, "create", {}, card_id)
    refresh_index(conn, cid)
    return cid


def update_contact(conn, cid: int, data: dict, user_id: int | None, action: str = "edit",
                   card_id: int | None = None) -> dict:
    """Apply the fields present in ``data``; record {field: [old, new]} in history."""
    old = get_contact(conn, cid)
    if old is None:
        raise KeyError(cid)
    changes: dict = {}
    sets: dict = {}
    for f in CONTACT_FIELDS:
        if f in data:
            v = str(data[f] or "").strip()
            if v != old[f]:
                changes[f] = [old[f], v]
                sets[f] = v
    if "phones" in data:
        v = clean_phones(data["phones"])
        if v != old["phones"]:
            changes["phones"] = [_phones_text(old["phones"]), _phones_text(v)]
            sets["phones"] = json.dumps(v, ensure_ascii=False)
    if "emails" in data:
        v = clean_emails(data["emails"])
        if v != old["emails"]:
            changes["emails"] = [", ".join(old["emails"]), ", ".join(v)]
            sets["emails"] = json.dumps(v)
    if sets or card_id:
        sets.update(updated_at=now(), updated_by=user_id)
        conn.execute(
            f"UPDATE contacts SET {', '.join(f'{k}=?' for k in sets)} WHERE id=?",
            list(sets.values()) + [cid],
        )
        _log(conn, cid, user_id, action, changes, card_id)
    refresh_index(conn, cid)
    return changes


def _phones_text(phones) -> str:
    return ", ".join(f"{PHONE_KINDS.get(p['kind'], '')} {p['number']}{('#' + p['ext']) if p.get('ext') else ''}".strip() for p in phones)


def default_apply(existing: dict, parsed: dict) -> list[str]:
    """Fields a newer card should overwrite: non-empty and different."""
    return [f for f in CONTACT_FIELDS if f not in ("note", "tags") and (parsed.get(f) or "").strip()
            and (parsed.get(f) or "").strip() != existing.get(f, "")]


def merge_into(conn, cid: int, parsed: dict, apply: list[str] | None, user_id: int | None,
               card_id: int | None, extra_note: str = "") -> dict:
    existing = get_contact(conn, cid)
    if existing is None:
        raise KeyError(cid)
    p = normalize_input(parsed)
    apply = default_apply(existing, p) if apply is None else apply
    data = {f: p[f] for f in apply if f in CONTACT_FIELDS}
    if extra_note and extra_note not in existing["note"]:
        data["note"] = "\n".join(x for x in (data.get("note", existing["note"]), extra_note) if x)
    # numbers and emails are never dropped by a merge: newest first, old ones kept
    data["phones"] = clean_phones(p["phones"] + existing["phones"])
    data["emails"] = clean_emails(p["emails"] + existing["emails"])
    return update_contact(conn, cid, data, user_id, action="merge", card_id=card_id)


def undo_card_merge(conn, cid: int, card_id: int, user_id: int | None) -> tuple[dict, list[str]]:
    """Put back what merging ``card_id`` into contact ``cid`` changed, as far as nothing changed
    those fields since. Records a 'split' entry. Returns (changes made, fields left as they are)."""
    h = conn.execute("SELECT * FROM history WHERE contact_id=? AND card_id=? AND action='merge'"
                     " ORDER BY id DESC LIMIT 1", (cid, card_id)).fetchone()
    data: dict = {}
    kept: list[str] = []
    if h:
        c = get_contact(conn, cid)
        later = set()
        for (ch,) in conn.execute("SELECT changes FROM history WHERE contact_id=? AND id>?", (cid, h["id"])):
            later |= set(json.loads(ch))
        for f, (old, new) in json.loads(h["changes"]).items():
            if f in later:
                kept.append(f)
            elif f in CONTACT_FIELDS:
                if c[f] == new:
                    data[f] = old
                else:
                    kept.append(f)
            elif f == "phones":
                if _phones_text(c["phones"]) == new:  # the history keeps the numbers as text
                    # matched by digits: the merge may have kept the card's spelling or kind
                    # of a number the contact already had ("電話 0212345678" for "手機 02-1234-5678")
                    before = set()
                    for piece in old.split(", ") if old else []:
                        num, _, ext = piece.partition("#")
                        before.add((phone_digits(num), ext.strip()))
                    data["phones"] = [p for p in c["phones"]
                                      if (phone_digits(p["number"]), p.get("ext") or "") in before]
                else:
                    kept.append(f)
            elif f == "emails":
                if ", ".join(c["emails"]) == new:
                    before = set(old.split(", ")) if old else set()
                    data["emails"] = [e for e in c["emails"] if e in before]
                else:
                    kept.append(f)
    if not h:  # e.g. the contact it was merged into was itself merged into this one later
        kept.append("merge_record")
    changes = update_contact(conn, cid, data, user_id, action="split", card_id=card_id)
    return changes, kept


def delete_contact(conn, cid: int, user_id: int | None) -> None:
    conn.execute("UPDATE contacts SET deleted=1, updated_at=?, updated_by=? WHERE id=?", (now(), user_id, cid))
    conn.execute("DELETE FROM contact_keys WHERE contact_id=?", (cid,))
    _log(conn, cid, user_id, "delete", {})


def restore_contact(conn, cid: int, user_id: int | None) -> None:
    conn.execute("UPDATE contacts SET deleted=0, updated_at=?, updated_by=? WHERE id=?", (now(), user_id, cid))
    _log(conn, cid, user_id, "restore", {})
    refresh_index(conn, cid)


# ------------------------------------------------------------------ matching

def find_matches(conn, parsed: dict, limit: int = 3) -> list[dict]:
    p = normalize_input(parsed)
    scores: dict[int, dict] = {}
    for kind, value in _keys_for(p):
        for (cid,) in conn.execute(
            "SELECT k.contact_id FROM contact_keys k JOIN contacts c ON c.id=k.contact_id"
            " WHERE k.kind=? AND k.value=? AND c.deleted=0",
            (kind, value),
        ):
            s = scores.setdefault(cid, {"contact_id": cid, "score": 0, "reasons": []})
            reason = KEY_REASONS[kind]
            if reason not in s["reasons"]:
                s["score"] += KEY_WEIGHTS[kind]
                s["reasons"].append(reason)
    out = sorted(scores.values(), key=lambda s: -s["score"])[:limit]
    for s in out:
        c = get_contact(conn, s["contact_id"])
        s["contact"] = c
        conflict = _name_conflict(p, c) if c else ""
        # a different name on the card means a person must decide, whatever else matches
        s["strong"] = s["score"] >= STRONG_MATCH and not conflict
        if conflict:
            s["reasons"].append(conflict)
        elif c and not s["strong"] and "姓名相同" in s["reasons"] and p["company"] and c["company"] and p["company"] != c["company"]:
            s["reasons"].append("公司不同（可能換工作，或同名不同人）")
    return out


def _name_conflict(p: dict, c: dict) -> str:
    a, b = search_norm(p.get("name")), search_norm(c.get("name"))
    if a and b:
        return "" if a == b else f"但姓名不同（{c['name']} ≠ {p['name']}）"
    a, b = search_norm(p.get("name_en")), search_norm(c.get("name_en"))
    if a and b and a != b:
        return f"但英文姓名不同（{c['name_en']} ≠ {p['name_en']}）"
    return ""


# -------------------------------------------------------------------- search

QUERY_FIELDS = {
    "name": ("name", "name_en"), "姓名": ("name", "name_en"), "名字": ("name", "name_en"),
    "company": ("company", "company_en"), "公司": ("company", "company_en"),
    "title": ("title", "title_en", "department"), "職稱": ("title", "title_en", "department"),
    "職位": ("title", "title_en", "department"), "部門": ("department",), "dept": ("department",),
    "email": ("emails",), "mail": ("emails",), "phone": ("phones",), "tel": ("phones",),
    "電話": ("phones",), "手機": ("phones",), "address": ("address", "address_en"),
    "addr": ("address", "address_en"), "地址": ("address", "address_en"),
    "tag": ("tags",), "標籤": ("tags",), "note": ("note",), "備註": ("note",),
}
SCORE = {
    "name": 10, "name_en": 10, "company": 6, "company_en": 6, "title": 4, "title_en": 4,
    "department": 3, "emails": 5, "phones": 5, "tags": 4, "note": 2, "address": 2, "address_en": 2,
}


def parse_query(q: str) -> list[tuple[tuple[str, ...] | None, str]]:
    terms = []
    for tok in re.findall(r'(\S+?[:：]"[^"]+"|"[^"]+"|\S+)', q or ""):
        field = None
        m = re.match(r"^([^:：]+)[:：](.+)$", tok)
        if m and m.group(1).lower() in QUERY_FIELDS:
            field, tok = QUERY_FIELDS[m.group(1).lower()], m.group(2)
        tok = tok.strip('"')
        if tok:
            terms.append((field, tok))
    return terms


def _field_text(c: dict, f: str) -> str:
    if f == "phones":
        return " ".join(p["number"] + " " + phone_digits(p["number"]) for p in c["phones"])
    if f == "emails":
        return " ".join(c["emails"])
    return c.get(f, "")


def _term_value(tok: str) -> str:
    return phone_digits(tok) if looks_like_phone_query(tok) else search_norm(tok)


def _like(v: str) -> str:
    return "%" + v.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"


def search(conn, q: str, limit: int = 50, offset: int = 0, include_deleted: bool = False) -> dict:
    terms = parse_query(q)
    where = ["deleted=0"] if not include_deleted else ["deleted=1"]
    args: list = []
    for _, tok in terms:
        where.append("search_text LIKE ? ESCAPE '\\'")
        args.append(_like(_term_value(tok)))
    sql = f"SELECT * FROM contacts WHERE {' AND '.join(where)}"
    if not terms:
        total = conn.execute(sql.replace("SELECT *", "SELECT COUNT(*)"), args).fetchone()[0]
        rows = conn.execute(sql + " ORDER BY updated_at DESC LIMIT ? OFFSET ?", args + [limit, offset]).fetchall()
        return {"total": total, "results": _with_thumbs(conn, [row_to_contact(r) for r in rows])}

    scored = []
    for row in conn.execute(sql, args):
        c = row_to_contact(row)
        score, ok = 0, True
        matched: set[str] = set()
        for fields, tok in terms:
            v = _term_value(tok)
            hit = 0
            for f in fields or SCORE:
                t = search_norm(_field_text(c, f))
                if v and v in t:
                    hit = max(hit, SCORE[f] * (2 if t == v else 1))
                    matched.add(f)
            if fields and not hit:
                ok = False
                break
            score += hit or 1  # 1 = matched only in raw OCR text / old values
        if ok:
            c["_score"] = score
            c["_matched"] = sorted(matched)
            scored.append(c)
    scored.sort(key=lambda c: c["updated_at"], reverse=True)
    scored.sort(key=lambda c: c["_score"], reverse=True)  # stable: newest first within a score
    return {"total": len(scored), "results": _with_thumbs(conn, scored[offset: offset + limit])}


def _with_thumbs(conn, results: list[dict]) -> list[dict]:
    """Attach the newest confirmed card image id to each result (a front side, if there is one:
    the back of a card is often only a logo)."""
    ids = [c["id"] for c in results]
    if not ids:
        return results
    rows = conn.execute(
        "SELECT contact_id, COALESCE(MAX(CASE WHEN COALESCE(front_id, 0) = 0 THEN id END), MAX(id)) FROM cards"
        f" WHERE status='confirmed' AND contact_id IN ({','.join('?' * len(ids))}) GROUP BY contact_id",
        ids,
    ).fetchall()
    latest = {r[0]: r[1] for r in rows}
    for c in results:
        c["card_id"] = latest.get(c["id"])
    return results


# -------------------------------------------------------------------- export

def _phone_by_kind(c, kind):
    return " / ".join(p["number"] + (f"#{p['ext']}" if p.get("ext") else "") for p in c["phones"] if p["kind"] == kind)


def _cell(v) -> str:
    """Stop Excel from running cell text as a formula (=HYPERLINK..., +886 ...)."""
    v = "" if v is None else str(v)
    return "'" + v if v[:1] in ("=", "+", "-", "@", "\t", "\r") else v


def to_csv(contacts: list[dict]) -> str:
    buf = io.StringIO()
    buf.write("\ufeff")  # Excel opens UTF-8 CSV correctly with a BOM
    w = csv.writer(buf)
    w.writerow(["姓名", "英文姓名", "公司", "英文公司", "部門", "職稱", "英文職稱", "手機", "電話", "傳真",
                "Email", "地址", "英文地址", "網站", "LINE", "統編", "標籤", "備註", "建立時間", "更新時間"])
    for c in contacts:
        w.writerow([_cell(v) for v in (
            c["name"], c["name_en"], c["company"], c["company_en"], c["department"], c["title"],
            c["title_en"], _phone_by_kind(c, "mobile"), _phone_by_kind(c, "office"),
            _phone_by_kind(c, "fax"), " / ".join(c["emails"]), c["address"], c["address_en"],
            c["website"], c["line_id"], c["tax_id"], c["tags"], c["note"], c["created_at"], c["updated_at"])])
    return buf.getvalue()


def _vesc(s: str) -> str:
    return (s or "").replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,").replace("\n", "\\n")


def to_vcard(c: dict) -> str:
    name = c["name"] or c["name_en"] or c["company"]
    if c["name"]:
        n = 2 if c["name"][:2] in SURNAMES_2 and len(c["name"]) >= 3 else 1
        family, given = c["name"][:n], c["name"][n:]
    elif c["name_en"]:
        parts = c["name_en"].split()
        family, given = (parts[-1], " ".join(parts[:-1])) if len(parts) > 1 else (parts[0], "")
    else:
        family, given = "", ""
    lines = ["BEGIN:VCARD", "VERSION:3.0", f"N:{_vesc(family)};{_vesc(given)};;;", f"FN:{_vesc(name)}"]
    if c["company"] or c["company_en"]:
        lines.append(f"ORG:{_vesc(c['company'] or c['company_en'])};{_vesc(c['department'])}")
    if c["title"] or c["title_en"]:
        lines.append(f"TITLE:{_vesc(c['title'] or c['title_en'])}")
    types = {"mobile": "CELL", "office": "WORK,VOICE", "fax": "WORK,FAX", "other": "VOICE"}
    for p in c["phones"]:
        num = p["number"] + (f",{p['ext']}" if p.get("ext") else "")
        lines.append(f"TEL;TYPE={types.get(p['kind'], 'VOICE')}:{num}")
    for e in c["emails"]:
        lines.append(f"EMAIL;TYPE=INTERNET:{e}")
    if c["address"] or c["address_en"]:
        lines.append(f"ADR;TYPE=WORK:;;{_vesc(c['address'] or c['address_en'])};;;;")
    if c["website"]:
        url = c["website"] if c["website"].startswith("http") else "http://" + c["website"]
        lines.append(f"URL:{url}")
    note = "\n".join(x for x in [c["name_en"] and f"English: {c['name_en']} {c['title_en']}".strip(), c["note"]] if x)
    if note:
        lines.append(f"NOTE:{_vesc(note)}")
    lines.append("END:VCARD")
    return "\r\n".join(lines) + "\r\n"
