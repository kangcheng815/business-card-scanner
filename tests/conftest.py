"""Shared test setup: a throw-away data folder and an API client."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

SAMPLES = ROOT / "tests" / "samples"


def use_data_dir(monkeypatch, data: Path) -> None:
    from app import config

    for attr, val in {
        "DATA_DIR": data, "INBOX_DIR": data / "inbox", "DB_PATH": data / "cards.sqlite3",
        "UPLOAD_DIR": data / "uploads", "CARD_DIR": data / "cards", "PROCESSED_DIR": data / "inbox" / "_已處理",
    }.items():
        monkeypatch.setattr(config, attr, val)


@pytest.fixture(scope="session", autouse=True)
def samples():
    import make_samples

    if not (SAMPLES / "card_h.png").exists():
        make_samples.main(SAMPLES)
    return SAMPLES


@pytest.fixture()
def client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    use_data_dir(monkeypatch, tmp_path / "data")
    from app.main import create_app

    with TestClient(create_app(start_worker=False)) as c:
        yield c
