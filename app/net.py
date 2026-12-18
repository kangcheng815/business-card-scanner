"""Addresses that colleagues and phones can use to open this server."""
from __future__ import annotations

import socket

from . import config


def lan_ip() -> str:
    """Address of the network card that has the default route ('' when offline)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))  # sends nothing, only picks a route
            ip = s.getsockname()[0]
    except OSError:
        return ""
    return "" if ip.startswith("127.") else ip


def urls() -> dict[str, str]:
    port = "" if config.PORT == 80 else f":{config.PORT}"
    name = f"http://{socket.gethostname()}{port}"
    ip = lan_ip()
    phone = config.PUBLIC_URL or (f"http://{ip}{port}" if ip else name)
    return {"name": name, "phone": phone}