"""Run the server against a separate data folder (for trying things without touching data/).

python tests/demo_server.py <data_dir> [port]
"""
import os
import sys
from pathlib import Path

os.environ["CARDS_DATA_DIR"] = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).parent / "demo-data")
os.environ["CARDS_PORT"] = sys.argv[2] if len(sys.argv) > 2 else "8765"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.__main__ import main  # noqa: E402

main()
