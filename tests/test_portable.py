"""The data folder keeps working after it is copied to another folder, another PC or a NAS."""
from __future__ import annotations

import pytest
from conftest import SAMPLES

from app import config, db, worker


def test_new_files_are_recorded_relative_to_the_data_folder(client):
    files = [("files", ("card_a.png", (SAMPLES / "card_a.png").read_bytes(), "image/png"))]
    assert client.post("/api/uploads", files=files).status_code == 200
    worker.run_until_idle()
    with db.tx() as conn:
        up = conn.execute("SELECT stored_path FROM uploads").fetchone()[0]
        cards = [r[0] for r in conn.execute("SELECT image_path FROM cards")]
    assert up == "uploads/1_card_a.png"
    assert cards and all(c.startswith("cards/") and c.endswith(".jpg") for c in cards)
    assert client.get("/api/cards/1/image").status_code == 200


@pytest.mark.parametrize("old_data", [r"C:\Users\someone\名片整理系統\data", "/volume1/docker/old/data"])
def test_paths_written_by_older_versions_elsewhere(client, old_data):
    sep = "\\" if "\\" in old_data else "/"
    png = (SAMPLES / "card_a.png").read_bytes()
    (config.CARD_DIR / "1.jpg").write_bytes(png)
    (config.UPLOAD_DIR / "1_card_a.png").write_bytes(png)
    with db.tx() as conn:
        conn.execute("INSERT INTO uploads(id, filename, sha256, stored_path, status, created_at)"
                     " VALUES (1, 'card_a.png', 'x', ?, 'done', '2026-11-27T16:43:24')",
                     (sep.join([old_data, "uploads", "1_card_a.png"]),))
        conn.execute("INSERT INTO cards(id, upload_id, image_path, created_at) VALUES (1, 1, ?, '2026-11-27T16:43:26')",
                     (sep.join([old_data, "cards", "1.jpg"]),))
    # found right away ...
    assert client.get("/api/cards/1/image").status_code == 200
    assert client.get("/api/uploads/1/pages/1").json()["pages"] == 1
    # ... and rewritten to the portable form on the next start
    db.init_db()
    with db.tx() as conn:
        assert conn.execute("SELECT image_path FROM cards").fetchone()[0] == "cards/1.jpg"
        assert conn.execute("SELECT stored_path FROM uploads").fetchone()[0] == "uploads/1_card_a.png"
    assert client.get("/api/cards/1/image").status_code == 200


def test_relative_settings_are_relative_to_the_program_folder():
    assert config._dir("data") == config.ROOT / "data"
    assert config._dir(config.ROOT / "x") == config.ROOT / "x"
    assert config.data_file("") is None
