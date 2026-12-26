"""Start an interactive local training mailbox. No browser launches by default."""

import argparse
from pathlib import Path

from .server import LocalServer
from .session import LAYOUTS, THEMES, Session


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Existing parent directory on a local disk",
    )
    p.add_argument("--seed", type=int, default=173)
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--theme", choices=THEMES, default=THEMES[0])
    p.add_argument("--layout", choices=LAYOUTS, default=LAYOUTS[0])
    a = p.parse_args()
    if not 0 <= a.seed <= 2**31 - 1 or not 0 <= a.port <= 65535:
        p.error("Invalid seed or port")
    session = Session(a.root, a.seed, theme=a.theme, layout=a.layout)
    with LocalServer(session, a.port) as server:
        print(
            f"Открой {server.url}/mail\nФайлы в папке {session.files.root}\nДля остановки нажми Ctrl+C.",
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
