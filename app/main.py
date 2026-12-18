"""Web server: JSON API + single-page UI. Run with `python -m app` (see start.bat).

No accounts: everyone who can open the page on the office network can upload and search
(the office asked for exactly that). Keep the port off the internet.
"""
from __future__ import annotations

import json
import logging
import re
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import quote

import cv2
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import io
import segno
from . import config, contacts, db, ingest, net, ocr, review, worker

log = logging.getLogger("cards")
STATIC = Path(__file__).parent / "static"
MAX_UPLOAD_BYTES = 60 * 1024 * 1024

_worker: worker.Worker | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _worker
    db.init_db()
    app.state.ocr_problem = ocr.problem()
    if app.state.ocr_problem:
        log.warning("OCR: %s", app.state.ocr_problem)
    else:
        log.info("OCR engine: %s", ocr.engine())
    if app.state.start_worker:
        _worker = worker.Worker()
        _worker.start()
    yield
    if _worker:
        _worker.stop()


class _FreshStatic(StaticFiles):
    """app.js / style.css must never be served from a stale browser cache: an old app.js
    talking to a newer server breaks (e.g. reading a response field that has moved).
    no-cache = always ask the server, which answers 304 via the ETag when nothing changed."""

    def file_response(self, *args, **kwargs):
        resp = super().file_response(*args, **kwargs)
        resp.headers["Cache-Control"] = "no-cache"
        return resp


def create_app(start_worker: bool = True) -> FastAPI:
    app = FastAPI(title="名片整理系統", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.start_worker = start_worker
    app.mount("/static", _FreshStatic(directory=STATIC), name="static")
    _routes(app)
    return app


# ------------------------------------------------------------------ deps

def conn_dep():
    conn = db.connect()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# scope="function": commit (or rollback) finishes before the response is sent, so a
# client that got 200 can rely on the data being saved.
DB = Depends(conn_dep, scope="function")
_recut_lock = threading.Lock()


# ---------------------------------------------------------------- models

class ConfirmIn(BaseModel):
    mode: str                      # new | merge
    contact_id: int | None = None
    fields: dict | None = None     # corrected values from the review form
    apply: list[str] | None = None  # for merge: which fields the card overwrites


class ContactIn(BaseModel):
    fields: dict


class RecutIn(BaseModel):
    keep: list[int] = []                         # pending cards on this page to leave as they are
    boxes: list[list[list[float]]] = []          # new cards: 4 corners [x, y] in page pixels


def _jpeg(img, quality=85) -> Response:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return Response(buf.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-cache"})


# ---------------------------------------------------------------- routes

def _routes(app: FastAPI) -> None:
    @app.get("/", response_class=HTMLResponse)
    def index():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})

    # ---- uploads
    @app.post("/api/uploads")
    def upload(files: list[UploadFile] = File(...), split: bool = Form(True)):
        # plain def: FastAPI runs it in a worker thread, so writing files / SQLite never blocks other requests
        out = []
        for f in files[:200]:
            ext = Path(f.filename or "").suffix.lower()
            data = f.file.read(MAX_UPLOAD_BYTES + 1)
            if ext not in ingest.SUPPORTED_EXT and data[:5] != b"%PDF-":
                out.append({"filename": f.filename, "status": "error", "error": f"不支援的檔案類型 {ext or '(無副檔名)'}"})
                continue
            if len(data) > MAX_UPLOAD_BYTES:
                out.append({"filename": f.filename, "status": "error", "error": "檔案超過 60MB"})
                continue
            out.append(worker.save_upload(data, f.filename or "upload", None, "web", split))
        return out

    @app.get("/api/uploads")
    def uploads(limit: int = 30, conn=DB):
        rows = conn.execute(
            "SELECT id, filename, source, status, error, card_count, created_at, finished_at"
            " FROM uploads ORDER BY id DESC LIMIT ?",
            (min(limit, 200),),
        ).fetchall()
        queued = conn.execute("SELECT COUNT(*) FROM uploads WHERE status IN ('queued','processing')").fetchone()[0]
        return {"queued": queued, "uploads": [dict(r) for r in rows]}

    # ---- manual re-cut of a page (cards packed edge to edge, or a wrong automatic cut)
    def _upload_page(conn, uid: int, page: int):
        up = conn.execute("SELECT * FROM uploads WHERE id=?", (uid,)).fetchone()
        src = config.data_file(up["stored_path"]) if up else None
        if src is None or not src.exists():
            raise HTTPException(404, "找不到原始檔案")
        try:
            return up, ingest.page_image(src.read_bytes(), up["filename"], page)
        except KeyError:
            raise HTTPException(404, "沒有這一頁")

    @app.get("/api/uploads/{uid}/pages/{page}")
    def page_info(uid: int, page: int, conn=DB):
        up, img = _upload_page(conn, uid, page)
        pages = ingest.page_count(config.data_file(up["stored_path"]).read_bytes(), up["filename"])
        return {"width": img.shape[1], "height": img.shape[0], "pages": pages,
                "cards": review.page_cards(conn, uid, page)}

    @app.get("/api/uploads/{uid}/pages/{page}/image")
    def page_img(uid: int, page: int, conn=DB):
        _, img = _upload_page(conn, uid, page)
        f = 1600 / max(img.shape[:2])
        if f < 1:
            img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        return _jpeg(img)

    @app.post("/api/uploads/{uid}/pages/{page}/recut")
    def page_recut(uid: int, page: int, body: RecutIn, conn=DB):
        up, img = _upload_page(conn, uid, page)
        if up["status"] in ("queued", "processing"):
            raise HTTPException(409, "這個檔案還在辨識中，完成後再重新切割")
        if len(body.boxes) > 60:
            raise HTTPException(400, "一頁最多 60 張")
        H, W = img.shape[:2]
        boxes = []
        for b in body.boxes:
            try:
                boxes.append(review.clean_box(b, W, H))
            except ValueError as e:
                raise HTTPException(400, str(e))
        with _recut_lock:  # one re-cut at a time: a double click cannot create the cards twice
            try:
                made = review.recut(conn, uid, page, img, body.keep, boxes)
            except ValueError as e:
                raise HTTPException(400, str(e))
        return {"created": made}

    # ---- review
    @app.get("/api/review")
    def review_list(limit: int = 50, conn=DB):
        return {"count": review.pending_count(conn), "cards": review.pending(conn, min(limit, 200))}

    @app.post("/api/review/confirm-all")
    def review_confirm_all(conn=DB):
        return review.confirm_all(conn, None)

    @app.post("/api/cards/{card_id}/confirm")
    def card_confirm(card_id: int, body: ConfirmIn, conn=DB):
        try:
            cid = review.confirm(conn, card_id, None, body.mode, body.contact_id, body.fields, body.apply)
        except KeyError:
            raise HTTPException(404, "找不到名片或聯絡人")
        except ValueError as e:
            raise HTTPException(409, str(e))
        return {"contact_id": cid}

    @app.post("/api/cards/{card_id}/discard")
    def card_discard(card_id: int, conn=DB):
        try:
            review.discard(conn, card_id, None)
        except KeyError:
            raise HTTPException(404, "找不到名片")
        except ValueError as e:
            raise HTTPException(409, str(e))
        return {"ok": True}

    @app.post("/api/cards/{card_id}/rotate")
    def card_rotate(card_id: int, clockwise: bool = True, conn=DB):
        """Rotate one side; answers with the whole review entry (both sides) read again."""
        try:
            review.rotate(conn, card_id, clockwise)
            return {"card": review.item_for(conn, card_id)}
        except KeyError:
            raise HTTPException(404, "找不到名片")
        except ValueError as e:
            raise HTTPException(409, str(e))

    @app.post("/api/cards/{card_id}/turn")
    def card_turn(card_id: int, clockwise: bool = True, conn=DB):
        """Rotate a card already filed under a contact."""
        try:
            review.turn_filed(conn, card_id, clockwise)
            return {"ok": True}
        except KeyError:
            raise HTTPException(404, "找不到名片")
        except ValueError as e:
            raise HTTPException(409, str(e))

    @app.post("/api/cards/{card_id}/split")
    def card_split(card_id: int, conn=DB):
        """A card merged into the wrong contact becomes a contact of its own."""
        try:
            return review.split_off(conn, card_id)
        except KeyError:
            raise HTTPException(404, "找不到名片")
        except ValueError as e:
            raise HTTPException(409, str(e))

    @app.post("/api/cards/{card_id}/unpair")
    def card_unpair(card_id: int, conn=DB):
        """Not the back of that card after all: both become entries of their own."""
        try:
            front = review.unpair(conn, card_id)
            return {"cards": [review.item_for(conn, front), review.item_for(conn, card_id)]}
        except KeyError:
            raise HTTPException(404, "找不到名片")
        except ValueError as e:
            raise HTTPException(409, str(e))

    @app.get("/api/cards/{card_id}/image")
    def card_image(card_id: int, conn=DB):
        try:
            path = config.data_file(review.card_image_path(conn, card_id))
        except KeyError:
            raise HTTPException(404)
        if path is None or not path.exists():
            raise HTTPException(404)
        return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "no-cache"})

    @app.post("/api/match")
    def match(body: ContactIn, conn=DB):
        return contacts.find_matches(conn, body.fields)

    # ---- contacts
    @app.get("/api/contacts")
    def contact_search(q: str = "", limit: int = 50, offset: int = 0, deleted: bool = False, conn=DB):
        return contacts.search(conn, q, min(limit, 500), max(offset, 0), include_deleted=deleted)

    @app.get("/api/contacts/export.csv")
    def contact_export(q: str = "", conn=DB):
        res = contacts.search(conn, q, limit=100000)
        name = quote("名片匯出.csv")
        return Response(contacts.to_csv(res["results"]), media_type="text/csv; charset=utf-8",
                        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{name}"})

    @app.get("/api/contacts/{cid}")
    def contact_get(cid: int, conn=DB):
        c = contacts.get_contact(conn, cid)
        if not c:
            raise HTTPException(404, "找不到聯絡人")
        # newest card first, each followed by its back side
        cards = [review.card_dict(r) for r in conn.execute(
            "SELECT * FROM cards WHERE contact_id=? AND status='confirmed'"
            " ORDER BY CASE WHEN front_id > 0 THEN front_id ELSE id END DESC, front_id > 0, id", (cid,))]
        hist = [dict(r) for r in conn.execute("SELECT * FROM history WHERE contact_id=? ORDER BY id DESC", (cid,))]
        for h in hist:
            h["changes"] = json.loads(h["changes"])
        return {"contact": c, "cards": cards, "history": hist, "labels": contacts.FIELD_LABELS}

    @app.post("/api/contacts")
    def contact_create(body: ContactIn, conn=DB):
        return {"id": contacts.create_contact(conn, body.fields, None)}

    @app.put("/api/contacts/{cid}")
    def contact_update(cid: int, body: ContactIn, conn=DB):
        try:
            changes = contacts.update_contact(conn, cid, body.fields, None)
        except KeyError:
            raise HTTPException(404, "找不到聯絡人")
        return {"changes": changes}

    @app.delete("/api/contacts/{cid}")
    def contact_delete(cid: int, conn=DB):
        if not contacts.get_contact(conn, cid):
            raise HTTPException(404, "找不到聯絡人")
        contacts.delete_contact(conn, cid, None)
        return {"ok": True}

    @app.post("/api/contacts/{cid}/restore")
    def contact_restore(cid: int, conn=DB):
        if not contacts.get_contact(conn, cid):
            raise HTTPException(404, "找不到聯絡人")
        contacts.restore_contact(conn, cid, None)
        return {"ok": True}

    @app.post("/api/contacts/{cid}/merge-into/{target}")
    def contact_merge(cid: int, target: int, conn=DB):
        """Fold a duplicate contact into another; its cards move along."""
        src, dst = contacts.get_contact(conn, cid), contacts.get_contact(conn, target)
        if not src or not dst or cid == target:
            raise HTTPException(400, "聯絡人不正確")
        if src["deleted"] or dst["deleted"]:
            raise HTTPException(400, "已刪除的聯絡人不能合併，請先還原")
        fill = {f: src[f] for f in contacts.CONTACT_FIELDS if src[f] and not dst[f]}
        if src["note"] and dst["note"] and src["note"] not in dst["note"]:
            fill["note"] = f"{dst['note']}\n{src['note']}"
        if src["tags"] and dst["tags"]:
            tags = re.split(r"[,，\s]+", f"{dst['tags']} {src['tags']}")
            fill["tags"] = " ".join(dict.fromkeys(t for t in tags if t))
        fill["phones"] = dst["phones"] + src["phones"]
        fill["emails"] = dst["emails"] + src["emails"]
        conn.execute("UPDATE cards SET contact_id=? WHERE contact_id=?", (target, cid))
        contacts.update_contact(conn, target, fill, None, action="merge")
        contacts.delete_contact(conn, cid, None)
        return {"id": target}

    @app.get("/api/contacts/{cid}/vcard")
    def contact_vcard(cid: int, conn=DB):
        c = contacts.get_contact(conn, cid)
        if not c:
            raise HTTPException(404)
        name = quote(f"{c['name'] or c['name_en'] or 'contact'}.vcf")
        return Response(contacts.to_vcard(c), media_type="text/vcard; charset=utf-8",
                        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{name}"})

    @app.get("/api/stats")
    def stats(request: Request, conn=DB):
        one = lambda sql: conn.execute(sql).fetchone()[0]  # noqa: E731
        return {
            "contacts": one("SELECT COUNT(*) FROM contacts WHERE deleted=0"),
            "companies": one("SELECT COUNT(DISTINCT lower(CASE WHEN company<>'' THEN company ELSE company_en END))"
                             " FROM contacts WHERE deleted=0 AND (company<>'' OR company_en<>'')"),
            "pending": review.pending_count(conn),
            "queued": one("SELECT COUNT(*) FROM uploads WHERE status IN ('queued','processing')"),
            "inbox_dir": config.INBOX_DISPLAY or str(config.INBOX_DIR),
            "ocr_problem": getattr(request.app.state, "ocr_problem", ""),
            "ocr_engine": ocr.label(),
            "urls": net.urls(),
        }

    @app.get("/api/qr.svg")
    def qr():
        buf = io.BytesIO()
        segno.make(net.urls()["phone"]).save(buf, kind="svg", scale=5, light="white")
        return Response(buf.getvalue(), media_type="image/svg+xml", headers={"Cache-Control": "no-cache"})
