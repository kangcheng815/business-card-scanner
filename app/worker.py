"""Upload queue + background OCR worker + inbox folder watcher.

Files arrive two ways:
  * web upload (computer or phone browser) -> save_upload()
  * a watched folder (printer "scan to folder", OneDrive, phone sync) -> scan_inbox()
Both land in the same queue; one background thread runs OCR so the web stays responsive.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import threading
import time
from datetime import date
from pathlib import Path

from . import config, db, ingest, sides
from .parser import parse_card

log = logging.getLogger("cards.worker")
_wake = threading.Event()


def _safe_name(name: str) -> str:
    name = Path(name or "upload").name
    name = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", name).strip(" .") or "upload"
    return name[-120:]


def save_upload(data: bytes, filename: str, user_id: int | None, source: str = "web", split: bool = True) -> dict:
    sha = hashlib.sha256(data).hexdigest()
    safe = _safe_name(filename)
    with db.tx() as conn:
        conn.execute("BEGIN IMMEDIATE")  # check-then-insert must not interleave with another upload
        # same bytes already queued, or already produced cards someone kept -> skip.
        # If every card from it was discarded (or it failed), let the file be processed again.
        dup = conn.execute(
            "SELECT u.id FROM uploads u WHERE u.sha256=? AND (u.status IN ('queued','processing')"
            " OR (u.status='done' AND EXISTS (SELECT 1 FROM cards c WHERE c.upload_id=u.id AND c.status<>'discarded')))"
            " ORDER BY u.id LIMIT 1",
            (sha,),
        ).fetchone()
        status = "duplicate" if dup else "queued"
        err = f"與先前上傳的檔案 #{dup['id']} 完全相同，已略過" if dup else ""
        cur = conn.execute(
            "INSERT INTO uploads(filename, sha256, stored_path, source, split, status, error, uploaded_by, created_at)"
            " VALUES (?,?,?,?,?,?,?,?,?)",
            (safe, sha, "", source, int(split), status, err, user_id, db.now()),
        )
        uid = cur.lastrowid
        if not dup:
            path = config.UPLOAD_DIR / f"{uid}_{safe}"
            path.write_bytes(data)
            conn.execute("UPDATE uploads SET stored_path=? WHERE id=?", (config.stored_path(path), uid))
    _wake.set()
    return {"id": uid, "filename": safe, "status": status, "error": err}


def _claim_next() -> dict | None:
    with db.tx() as conn:
        row = conn.execute("SELECT * FROM uploads WHERE status='queued' ORDER BY id LIMIT 1").fetchone()
        if not row:
            return None
        conn.execute("UPDATE uploads SET status='processing' WHERE id=?", (row["id"],))
        return dict(row)


def lines_json(lines) -> str:
    return json.dumps([{"text": l.text, "x": round(l.x), "y": round(l.y), "w": round(l.w), "h": round(l.h)} for l in lines],
                      ensure_ascii=False)


def store_card(conn, upload_id: int, c: ingest.CardImage) -> int:
    """Insert one OCR'd card as pending (image file written alongside)."""
    parsed = parse_card(c.lines)
    cur = conn.execute(
        "INSERT INTO cards(upload_id, page, idx, image_path, ocr_text, ocr_lines, parsed, quad, page_w, page_h, created_at)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        (upload_id, c.page, c.index, "", "\n".join(l.text for l in c.lines), lines_json(c.lines),
         json.dumps(parsed, ensure_ascii=False), json.dumps(c.quad), c.page_size[0], c.page_size[1], db.now()),
    )
    path = config.CARD_DIR / f"{cur.lastrowid}.jpg"
    ingest.imwrite(path, c.image)
    conn.execute("UPDATE cards SET image_path=? WHERE id=?", (config.stored_path(path), cur.lastrowid))
    return cur.lastrowid


def process_upload(up: dict) -> None:
    try:
        src = config.data_file(up["stored_path"])
        if src is None:
            raise FileNotFoundError("沒有原始檔案")
        data = src.read_bytes()
        with db.tx() as conn:  # resuming after a restart: cards stored last time stay as they are
            stored = {(r[0], r[1]) for r in conn.execute("SELECT page, idx FROM cards WHERE upload_id=?", (up["id"],))}
        n = len(stored)
        # OCR runs outside any transaction; each card is stored in its own short one,
        # so colleagues confirming / editing are never blocked by a long scan.
        for c in ingest.iter_cards(data, up["filename"], split=bool(up["split"]), skip=stored):
            with db.tx() as conn:
                store_card(conn, up["id"], c)
            n += 1
        with db.tx() as conn:  # paired in the same step: the review list never shows a half-paired file
            pairs = sides.pair_upload(conn, up["id"])
            conn.execute(
                "UPDATE uploads SET status='done', card_count=?, finished_at=? WHERE id=?",
                (n, db.now(), up["id"]),
            )
        log.info("upload %s: %d card(s)%s", up["id"], n, f", {pairs} front/back pair(s)" if pairs else "")
    except Exception as e:  # keep the worker alive; show the error on the upload
        log.exception("upload %s failed", up["id"])
        with db.tx() as conn:
            done = conn.execute("SELECT COUNT(*) FROM cards WHERE upload_id=?", (up["id"],)).fetchone()[0]
            msg = f"{type(e).__name__}: {e}"[:400] + (f"（已存下前 {done} 張）" if done else "")
            try:
                sides.pair_upload(conn, up["id"])
            except Exception:  # the error message matters more than the pairing
                log.exception("upload %s: pairing failed", up["id"])
            conn.execute(
                "UPDATE uploads SET status='error', error=?, card_count=?, finished_at=? WHERE id=?",
                (msg, done, db.now(), up["id"]),
            )


_last_seen: dict[str, tuple[int, float]] = {}   # path -> (size, mtime) at the previous scan
_stuck: set[tuple[str, int, float]] = set()      # queued but could not be moved away


def scan_inbox() -> int:
    """Queue files dropped in the inbox folder, then move them to inbox/_已處理/<date>/.

    A scanner writing over the network can take a while, so a file is only read once its
    size and time stamp are unchanged since the previous scan and it is at least 10 s old."""
    n = 0
    if not config.INBOX_DIR.exists():
        return 0
    for p in sorted(config.INBOX_DIR.iterdir()):
        if not p.is_file() or p.suffix.lower() not in ingest.SUPPORTED_EXT or p.name.startswith(("~", ".")):
            continue
        try:
            st = p.stat()
            sig = (st.st_size, st.st_mtime)
            key = str(p)
            age = time.time() - st.st_mtime
            stable = _last_seen.get(key) == sig
            _last_seen[key] = sig
            # always two sightings with the same size/time, even for old time stamps:
            # a copy can keep the original's time while it is still being written
            if (key, *sig) in _stuck or st.st_size == 0 or age < 10 or not stable:
                continue
            data = p.read_bytes()
        except OSError:  # still locked by the scanner
            continue
        _last_seen.pop(key, None)
        save_upload(data, p.name, None, source="inbox")
        dest_dir = config.PROCESSED_DIR / date.today().isoformat()
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / p.name
        k = 1
        while dest.exists():
            dest = dest_dir / f"{p.stem}_{k}{p.suffix}"
            k += 1
        try:
            shutil.move(str(p), str(dest))
        except OSError:
            log.warning("could not move %s out of the inbox; it will not be imported again", p)
            _stuck.add((key, *sig))
        n += 1
    return n


class Worker(threading.Thread):
    def __init__(self):
        super().__init__(name="ocr-worker", daemon=True)
        self._halt = threading.Event()
        self._last_scan = 0.0

    def stop(self):
        self._halt.set()
        _wake.set()

    def run(self):
        while not self._halt.is_set():
            try:
                if time.time() - self._last_scan >= config.INBOX_POLL_SECONDS:
                    self._last_scan = time.time()
                    scan_inbox()
                job = _claim_next()
                if job:
                    process_upload(job)
                    continue
            except Exception:
                log.exception("worker loop error")
            _wake.wait(timeout=min(2.0, config.INBOX_POLL_SECONDS))
            _wake.clear()


def run_until_idle(timeout: float = 300) -> None:
    """Process the queue synchronously (tests / command line)."""
    end = time.time() + timeout
    while time.time() < end:
        job = _claim_next()
        if not job:
            return
        process_upload(job)
