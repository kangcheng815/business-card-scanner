"""SQLite storage. One file (data/cards.sqlite3) shared by everyone on the LAN through the web server."""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from . import config

SCHEMA = """
PRAGMA journal_mode=WAL;

CREATE TABLE IF NOT EXISTS users (
    id           INTEGER PRIMARY KEY,
    username     TEXT UNIQUE NOT NULL COLLATE NOCASE,
    display_name TEXT NOT NULL DEFAULT '',
    pw_hash      TEXT NOT NULL,
    is_admin     INTEGER NOT NULL DEFAULT 0,
    active       INTEGER NOT NULL DEFAULT 1,
    created_at   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS uploads (
    id          INTEGER PRIMARY KEY,
    filename    TEXT NOT NULL,
    sha256      TEXT NOT NULL,
    stored_path TEXT NOT NULL,
    source      TEXT NOT NULL DEFAULT 'web',      -- web | inbox
    split       INTEGER NOT NULL DEFAULT 1,       -- 1 = look for several cards per image
    status      TEXT NOT NULL DEFAULT 'queued',   -- queued | processing | done | error | duplicate
    error       TEXT NOT NULL DEFAULT '',
    card_count  INTEGER NOT NULL DEFAULT 0,
    uploaded_by INTEGER REFERENCES users(id),
    created_at  TEXT NOT NULL,
    finished_at TEXT
);
CREATE INDEX IF NOT EXISTS ix_uploads_status ON uploads(status);
CREATE INDEX IF NOT EXISTS ix_uploads_sha ON uploads(sha256);

CREATE TABLE IF NOT EXISTS contacts (
    id         INTEGER PRIMARY KEY,
    name       TEXT NOT NULL DEFAULT '',
    name_en    TEXT NOT NULL DEFAULT '',
    company    TEXT NOT NULL DEFAULT '',
    company_en TEXT NOT NULL DEFAULT '',
    department TEXT NOT NULL DEFAULT '',
    title      TEXT NOT NULL DEFAULT '',
    title_en   TEXT NOT NULL DEFAULT '',
    address    TEXT NOT NULL DEFAULT '',
    address_en TEXT NOT NULL DEFAULT '',
    website    TEXT NOT NULL DEFAULT '',
    line_id    TEXT NOT NULL DEFAULT '',
    tax_id     TEXT NOT NULL DEFAULT '',
    note       TEXT NOT NULL DEFAULT '',
    tags       TEXT NOT NULL DEFAULT '',
    phones     TEXT NOT NULL DEFAULT '[]',   -- JSON [{kind, number, ext}]
    emails     TEXT NOT NULL DEFAULT '[]',   -- JSON [str]
    search_text TEXT NOT NULL DEFAULT '',
    deleted    INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    created_by INTEGER REFERENCES users(id),
    updated_by INTEGER REFERENCES users(id)
);
CREATE INDEX IF NOT EXISTS ix_contacts_name ON contacts(name);

-- exact-match keys used to recognise the same person on a new card
CREATE TABLE IF NOT EXISTS contact_keys (
    contact_id INTEGER NOT NULL REFERENCES contacts(id) ON DELETE CASCADE,
    kind       TEXT NOT NULL,   -- email | mobile | phone | name_company | name_en_company
    value      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_keys ON contact_keys(kind, value);
CREATE INDEX IF NOT EXISTS ix_keys_contact ON contact_keys(contact_id);

CREATE TABLE IF NOT EXISTS cards (
    id          INTEGER PRIMARY KEY,
    upload_id   INTEGER NOT NULL REFERENCES uploads(id),
    contact_id  INTEGER REFERENCES contacts(id),
    page        INTEGER NOT NULL DEFAULT 1,
    idx         INTEGER NOT NULL DEFAULT 1,
    image_path  TEXT NOT NULL,
    ocr_text    TEXT NOT NULL DEFAULT '',
    ocr_lines   TEXT NOT NULL DEFAULT '[]',
    parsed      TEXT NOT NULL DEFAULT '{}',
    quad        TEXT NOT NULL DEFAULT '[]',       -- card corners on the page (page pixels)
    page_w      INTEGER NOT NULL DEFAULT 0,
    page_h      INTEGER NOT NULL DEFAULT 0,
    front_id    INTEGER,                          -- back side of that card (0 = a person split the pair), see sides.py
    status      TEXT NOT NULL DEFAULT 'pending',  -- pending | confirmed | discarded
    created_at  TEXT NOT NULL,
    reviewed_at TEXT,
    reviewed_by INTEGER REFERENCES users(id)
);
CREATE INDEX IF NOT EXISTS ix_cards_status ON cards(status);
CREATE INDEX IF NOT EXISTS ix_cards_contact ON cards(contact_id);

CREATE TABLE IF NOT EXISTS history (
    id         INTEGER PRIMARY KEY,
    contact_id INTEGER NOT NULL REFERENCES contacts(id),
    user_id    INTEGER REFERENCES users(id),
    card_id    INTEGER REFERENCES cards(id),
    action     TEXT NOT NULL,          -- create | merge | edit | delete | restore
    changes    TEXT NOT NULL DEFAULT '{}',   -- JSON {field: [old, new]}
    at         TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_history_contact ON history(contact_id);
"""


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def connect() -> sqlite3.Connection:
    # FastAPI may open the connection (dependency) and use it (sync endpoint) on different
    # threadpool threads; each connection still serves a single request at a time.
    conn = sqlite3.connect(config.DB_PATH, timeout=30, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=30000")
    return conn


@contextmanager
def tx():
    """Connection inside a transaction; commits on success, rolls back on error."""
    conn = connect()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _portable_paths(conn) -> None:
    r"""Older versions stored absolute paths (C:\Users\...\data\cards\1.jpg), which break when
    the data folder is copied to another folder or a NAS. Store them relative to the data folder."""
    for table, col in (("cards", "image_path"), ("uploads", "stored_path")):
        for rid, old in conn.execute(f"SELECT id, {col} FROM {table} WHERE {col}<>''").fetchall():
            new = config.portable(old)
            # an absolute path that still works and has no copy in the data folder is left alone
            if new != old and (config.DATA_DIR.joinpath(*new.split("/")).exists() or not Path(old).exists()):
                conn.execute(f"UPDATE {table} SET {col}=? WHERE id=?", (new, rid))


def init_db() -> None:
    config.ensure_dirs()
    conn = connect()
    try:
        conn.executescript(SCHEMA)
        # columns added after the first release
        have = {r[1] for r in conn.execute("PRAGMA table_info(cards)")}
        for col, ddl in (("quad", "TEXT NOT NULL DEFAULT '[]'"), ("page_w", "INTEGER NOT NULL DEFAULT 0"),
                         ("page_h", "INTEGER NOT NULL DEFAULT 0"), ("front_id", "INTEGER")):
            if col not in have:
                conn.execute(f"ALTER TABLE cards ADD COLUMN {col} {ddl}")
        conn.execute("CREATE INDEX IF NOT EXISTS ix_cards_front ON cards(front_id)")
        if "front_id" not in have:  # cards read before both sides were paired: pair them now
            from . import sides
            sides.pair_all(conn)
        _portable_paths(conn)
        # uploads interrupted by a restart go back into the queue
        conn.execute("UPDATE uploads SET status='queued' WHERE status='processing'")
        conn.commit()
    finally:
        conn.close()
