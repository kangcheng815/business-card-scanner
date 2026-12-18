"""python -m app  -> start the server and print the addresses phones / colleagues can open."""
from __future__ import annotations

import logging
import socket

import uvicorn

from . import config, net
from .main import create_app


def lan_addresses() -> list[str]:
    ips = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    try:  # the address used for the default route
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))
        ips.add(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    return sorted(ip for ip in ips if not ip.startswith("127."))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    print("=" * 60)
    print(" system started")
    print(f"  local:   http://localhost:{config.PORT}")
    print(f"  name :{net.urls()['name']}")
    for ip in lan_addresses():
        print(f"  same network : http://{ip}:{config.PORT}")
    print(f"  scan folder: {config.INBOX_DIR}")
    print(f"  OCR engine: {config.OCR_ENGINE}")
    print("=" * 60)
    uvicorn.run(create_app(), host=config.HOST, port=config.PORT, log_level="warning")


if __name__ == "__main__":
    main()
