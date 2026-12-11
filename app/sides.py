"""Front and back of the same card.

Cards scanned on both sides arrive as one file: page 1 holds one side of each card, page 2
the other. Each card's other side lies where it was, mirrored (a card-sleeve page turned
over like a book page, or each card flipped where it lay), and the whole page may have
shifted a little. Some backs are the English (or Chinese) version of the card, some carry
only a logo or a slogan, and the side with the details is not always on page 1.

pair_upload() links the two sides (cards.front_id on the back). The review screen shows a
pair as one item, combine() adds what the back says to the front's fields, and confirming
the pair keeps both images on the same contact.

cards.front_id: NULL = not the back of anything; 0 = a person split the pair (never paired
again); > 0 = this card is the back of that card.
"""
from __future__ import annotations

import json
import logging
import math
import re
from collections import defaultdict
from dataclasses import dataclass, field

from .contacts import clean_emails, clean_phones, is_shared_mailbox
from .normalize import cjk_ratio, phone_digits

log = logging.getLogger("cards.sides")

# where a card's other side should be on the next page, before the page shift is added
TRANSFORMS = {
    "mirror_x": lambda x, y, w, h: (w - x, y),   # turned over sideways (the usual way)
    "mirror_y": lambda x, y, w, h: (x, h - y),   # turned over top to bottom
    "same": lambda x, y, w, h: (x, y),           # each card flipped where it lay
    "turn": lambda x, y, w, h: (w - x, h - y),   # turned over and around
}
MAX_SHIFT = 0.25      # of the page width / height: farther than that is a different layout
POS_TOL = 0.35        # of a card's short side: how far a side may sit from where it should be
SIZE_TOL = 0.25       # both sides are the same size, give or take the detection

EN_FIELDS = ("name_en", "company_en", "title_en", "address_en")
ZH_FIELDS = ("name", "company", "title", "address", "department")
TEXT_FIELDS = ("name", "name_en", "company", "company_en", "department", "title", "title_en",
               "address", "address_en", "website", "line_id", "tax_id")
# anyone can have an address there: two different people's addresses prove nothing
PUBLIC_MAIL = {"gmail", "googlemail", "yahoo", "kimo", "hotmail", "outlook", "live", "msn", "icloud", "me",
               "mac", "qq", "163", "126", "hinet", "seed", "pchome", "so-net", "ezmail", "aol", "proton"}


# ------------------------------------------------------------- what a side says

def _edits(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _host(email: str) -> str:
    """'jwu@mail.nycu.edu.tw' -> 'nycu', 'x@ms45.hinet.net' -> 'hinet': the organisation part."""
    labels = email.partition("@")[2].split(".")
    named = [x for x in labels if x not in _GENERIC and not re.fullmatch(r"ms\d+", x)]
    return named[0] if named else labels[0]


_GENERIC = {"mail", "email", "mx", "smtp", "com", "edu", "org", "gov", "net", "co", "ac", "or", "go", "tw",
            "www", "biz", "info"}


def _same_email(a: str, b: str) -> bool:
    """Same address, allowing for OCR: a misread letter or two, a domain cut short."""
    if a == b:
        return True
    (la, _, da), (lb, _, db) = a.partition("@"), b.partition("@")
    short, long_ = sorted((la, lb), key=len)
    cut = len(short) >= 3 and short in long_   # 'ane@' read off a smudged 'lijane@'
    if not cut and (len(short) < 4 or _edits(la, lb) > (0 if len(short) < 6 else 1 if len(short) < 10 else 2)):
        return False
    ha, hb = _host(a), _host(b)
    # a long name before the @ read alike is already telling: allow two slips in the host then
    slack = 2 if la == lb and len(la) >= 5 else max(1, min(len(ha), len(hb)) // 3)
    return da.startswith(db) or db.startswith(da) or _edits(ha, hb) <= slack


def _emails(p: dict) -> set[str]:
    return {e for e in clean_emails(p.get("emails")) if "@" in e and not is_shared_mailbox(e)}


def _numbers(p: dict, kinds: tuple[str, ...], with_ext: bool) -> set[str]:
    out = set()
    for ph in clean_phones(p.get("phones")):
        d = phone_digits(ph["number"])
        if ph["kind"] in kinds and len(d) >= 8:
            out.add(d + (f"#{ph['ext']}" if with_ext and ph.get("ext") else ""))
    return out


def _same_number(a: str, b: str) -> bool:
    """One misread digit, or a number cut short / written with its country code."""
    a, b = a.lstrip("0"), b.lstrip("0")
    short, long_ = sorted((a, b), key=len)
    return _edits(a, b) <= 1 or (len(short) >= 7 and short in long_)


def _tw_mobile(d: str) -> bool:
    return len(d) == 10 and d.startswith("09")


def _marks(p: dict) -> set[str]:
    """Things two sides of one card share even when OCR garbles the rest: phone numbers,
    the organisation's mail / web domain, postal codes, house and tax numbers."""
    out = {phone_digits(ph["number"])[-7:] for ph in clean_phones(p.get("phones")) if len(phone_digits(ph["number"])) >= 7}
    out |= {"@" + _host(e) for e in clean_emails(p.get("emails")) if "@" in e and _host(e) not in PUBLIC_MAIL}
    web = re.search(r"([a-z0-9-]+)\.(?:com|org|gov|edu|net|co|ac|tw)\b", (p.get("website") or "").lower())
    if web and web.group(1) not in ("www", "http", "https"):
        out.add("@" + web.group(1))
    for f in ("address", "address_en", "tax_id"):
        out |= set(re.findall(r"\d{5,}", p.get(f) or ""))
    return out


@dataclass
class Evidence:
    support: int = 0      # 2 per personal e-mail / mobile / direct line in common, 1 for a shared line
    conflict: int = 0     # both name a person of one organisation (or a mobile), and they differ
    related: bool = False  # anything at all in common (support, a number, a domain)


def evidence(a: dict, b: dict) -> Evidence:
    """How sure we are that two parsed sides belong to the same person."""
    ev = Evidence()
    ea, eb = _emails(a), _emails(b)
    if any(_same_email(x, y) for x in ea for y in eb):
        ev.support += 2
    elif any(_host(x) == _host(y) and _host(x) not in PUBLIC_MAIL for x in ea for y in eb):
        ev.conflict += 1   # wang.sean@kbro / chen.chipin@kbro: two people of one company
    ma, mb = _numbers(a, ("mobile",), False), _numbers(b, ("mobile",), False)
    if any(_same_number(x, y) for x in ma for y in mb):
        ev.support += 2
    elif any(_tw_mobile(x) and _tw_mobile(y) for x in ma for y in mb):
        ev.conflict += 1   # two complete, different mobile numbers
    oa, ob = _numbers(a, ("office", "other"), True), _numbers(b, ("office", "other"), True)
    if oa & ob:
        ev.support += 2 if any("#" in x for x in oa & ob) else 1
    ev.related = bool(ev.support or _marks(a) & _marks(b))
    return ev


def identifies(p: dict) -> bool:
    """Carries something that belongs to one person (a card of its own, not just a back)."""
    return bool(_emails(p) or _numbers(p, ("mobile",), False))


def useful(p: dict) -> bool:
    """A side with contact details (the card itself or a version in another language),
    not just a logo, a slogan or a blank."""
    return bool(p.get("phones") or p.get("emails") or p.get("address") or p.get("address_en"))


def combine(front: dict, back: dict, front_text: str = "", back_text: str = "") -> dict:
    """Fields of a front + back pair, as the review form shows them.

    The front's values stay; the back fills what the front lacks. When the back is clearly
    the other language (the English side of a Chinese card), its fields in that language
    replace the front's, which are usually short or misread. Phones and e-mails of both
    sides are kept. A back with no contact details only adds a missing company / website."""
    out = dict(front)
    if not useful(back):
        for f in ("company", "company_en", "website"):
            if not (out.get(f) or "").strip() and (back.get(f) or "").strip():
                out[f] = back[f].strip()
        return out
    fz, bz = cjk_ratio(front_text), cjk_ratio(back_text)
    prefer = EN_FIELDS if bz < fz - 0.15 else ZH_FIELDS if bz > fz + 0.15 else ()
    for f in TEXT_FIELDS:
        b = (back.get(f) or "").strip()
        if b and (f in prefer or not (out.get(f) or "").strip()):
            out[f] = b
    out["phones"] = clean_phones(list(front.get("phones") or []) + list(back.get("phones") or []))
    out["emails"] = clean_emails(list(front.get("emails") or []) + list(back.get("emails") or []))
    return out


def needs_look(front: dict, back: dict) -> bool:
    """Both sides name a person and nothing ties them together: maybe two different
    people's cards in one sleeve pocket. Bulk confirm leaves these for a person."""
    return identifies(front) and identifies(back) and not evidence(front, back).support


# ------------------------------------------------------------------ geometry

@dataclass
class Side:
    id: int
    page: int
    status: str
    front_id: int | None
    parsed: dict
    x: float = 0.0
    y: float = 0.0
    long: float = 0.0
    short: float = 0.0
    page_w: float = 0.0
    page_h: float = 0.0
    placed: bool = False


def side_from_row(r) -> Side:
    s = Side(id=r["id"], page=r["page"], status=r["status"], front_id=r["front_id"],
             parsed=json.loads(r["parsed"] or "{}"))
    q = json.loads(r["quad"] or "[]")
    if len(q) == 4 and r["page_w"] and r["page_h"]:
        e = [math.dist(q[i], q[(i + 1) % 4]) for i in range(4)]
        a, b = (e[0] + e[2]) / 2, (e[1] + e[3]) / 2
        s.x, s.y = sum(p[0] for p in q) / 4, sum(p[1] for p in q) / 4
        s.long, s.short, s.page_w, s.page_h, s.placed = max(a, b), min(a, b), r["page_w"], r["page_h"], True
    return s


def _same_size(a: Side, b: Side) -> bool:
    return (abs(a.long - b.long) <= SIZE_TOL * max(a.long, b.long)
            and abs(a.short - b.short) <= SIZE_TOL * max(a.short, b.short))


@dataclass
class PagePairing:
    transform: str
    pairs: list[tuple[Side, Side, Evidence]] = field(default_factory=list)
    support: int = 0
    conflict: int = 0
    sure: int = 0          # pairs with a personal e-mail, mobile or direct line in common
    strangers: int = 0     # pairs where both sides have contact details and share nothing


def match_pages(first: list[Side], second: list[Side]) -> PagePairing | None:
    """If the second page shows the other side of the cards on the first page: which card
    lies where (None if it does not look like the other side)."""
    first = [f for f in first if f.placed]
    second = [b for b in second if b.placed]
    if not first or not second:
        return None
    W, H = first[0].page_w, first[0].page_h
    shorts = sorted(c.short for c in first + second)
    tol = POS_TOL * shorts[len(shorts) // 2]
    ev = {(i, j): evidence(f.parsed, b.parsed) for i, f in enumerate(first) for j, b in enumerate(second)}
    best, best_key = None, None
    for name, T in TRANSFORMS.items():
        pred = [T(f.x, f.y, W, H) for f in first]
        shifts = {(round((b.x - px) / (tol / 2)), round((b.y - py) / (tol / 2)))
                  for px, py in pred for b in second} | {(0, 0)}
        for sx, sy in shifts:
            dx, dy = sx * tol / 2, sy * tol / 2
            if abs(dx) > MAX_SHIFT * W or abs(dy) > MAX_SHIFT * H:
                continue
            cand = sorted((math.hypot(b.x - px - dx, b.y - py - dy), i, j)
                          for i, (px, py) in enumerate(pred) for j, b in enumerate(second))
            used_f, used_b, pairs, dist = set(), set(), [], 0.0
            for d, i, j in cand:
                if d > tol:
                    break
                if i in used_f or j in used_b or not _same_size(first[i], second[j]):
                    continue
                used_f.add(i)
                used_b.add(j)
                pairs.append((i, j))
                dist += d
            if not pairs:
                continue
            s = sum(ev[p].support for p in pairs)
            c = sum(ev[p].conflict for p in pairs)
            # evidence first (the same personal e-mail or mobile on two cards does not happen
            # by chance), then as many cards in place as possible, then the tightest fit
            key = (s - 2 * c, len(pairs), -dist)
            if best_key is None or key > best_key:
                best_key = key
                best = PagePairing(name, [(first[i], second[j], ev[(i, j)]) for i, j in pairs], s, c,
                                   sum(ev[p].support >= 2 for p in pairs))
    if best is None:
        return None
    best.strangers = sum(1 for f, b, e in best.pairs if not e.related and useful(f.parsed) and useful(b.parsed))
    # The same person's card on both pages at matching spots happens (two copies, an old and
    # a new card), so one sure pair is not enough on its own: the other pairs must not be
    # strangers. On real two-sided scans a couple of pairs share nothing only where OCR failed.
    sure = best.sure >= 2 or (best.sure == 1 and best.conflict == 0)
    if sure and best.strangers <= max(2, 2 * best.sure):
        return best
    return None


def plan(sides: list[Side]) -> list[tuple[int, int]]:
    """(front id, back id) links to add for one upload. Pages are taken two at a time
    (1+2, 3+4 ...); a page that is not the other side of the one before starts a new pair."""
    by_page: dict[int, list[Side]] = defaultdict(list)
    for s in sides:
        if s.status != "discarded":
            by_page[s.page].append(s)
    pending = {s.id for s in sides if s.status == "pending"}
    has_back = {s.front_id for s in sides if s.front_id and s.status == "pending"}

    def free(s: Side) -> bool:
        # a back whose front was re-cut away (discarded) may be linked again
        unlinked = s.front_id is None or (s.front_id > 0 and s.front_id not in pending)
        return s.status == "pending" and unlinked and s.id not in has_back

    links = []
    pages = sorted(by_page)
    i = 0
    while i < len(pages) - 1:
        a, b = pages[i], pages[i + 1]
        res = match_pages(by_page[a], by_page[b]) if b == a + 1 else None
        if res is None:
            i += 1
            continue
        for one, other, ev in res.pairs:
            if (ev.conflict and not ev.support) or not (free(one) and free(other)):
                continue  # e.g. two colleagues' cards back to back in one sleeve pocket
            # the side with the contact details leads (it is not always on the first page)
            front, back = (other, one) if useful(other.parsed) and not useful(one.parsed) else (one, other)
            links.append((front.id, back.id))
        i += 2
    return links


def pair_upload(conn, upload_id: int) -> int:
    """Link the two sides of the cards of an upload (pending cards only). Returns the count."""
    rows = conn.execute(
        "SELECT id, page, status, front_id, quad, page_w, page_h, parsed FROM cards WHERE upload_id=?",
        (upload_id,),
    ).fetchall()
    links = plan([side_from_row(r) for r in rows])
    conn.executemany("UPDATE cards SET front_id=? WHERE id=? AND status='pending'", links)
    return len(links)


def pair_all(conn) -> int:
    """Every finished upload (run once, when the front_id column is added). One upload that
    cannot be paired (a damaged row) is skipped, not allowed to stop the others for good."""
    n = 0
    for (uid,) in conn.execute("SELECT id FROM uploads WHERE status IN ('done','error') ORDER BY id").fetchall():
        try:
            n += pair_upload(conn, uid)
        except Exception:
            log.exception("upload %s: could not pair front and back sides", uid)
    return n
