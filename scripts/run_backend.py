"""Optional launcher that gives a clear message when the port is busy.

    python scripts/run_backend.py            # same as: uvicorn backend.main:app --reload
    python scripts/run_backend.py --no-reload

Host and port come from BACKEND_HOST / BACKEND_PORT in .env (defaults 127.0.0.1 and 8000).
"""

from __future__ import annotations

import argparse
import socket
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.config import load_settings  # noqa: E402


def port_is_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        return sock.connect_ex((host, port)) != 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-reload", action="store_true")
    args = parser.parse_args()
    settings = load_settings()
    if not port_is_free(settings.backend_host, settings.backend_port):
        print(
            f"Port {settings.backend_port} is already in use.\n"
            "Either the backend is already running in another terminal (close it), or another program uses the port.\n"
            "Change BACKEND_PORT in your .env file (and BACKEND_URL to match) to use a different port."
        )
        return 1
    import uvicorn

    uvicorn.run("backend.main:app", host=settings.backend_host, port=settings.backend_port, reload=not args.no_reload)
    return 0


if __name__ == "__main__":
    sys.exit(main())
