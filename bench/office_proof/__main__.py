"""Выполнять только в изолированной среде, на синтетических файлах."""

import argparse
import json
from pathlib import Path

from . import client, layouts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--layouts", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    folder = args.directory
    if folder.name != "office-proof" or folder.is_symlink():
        raise ValueError("Нужна собственная временная папка office-proof")
    if args.prepare:
        client.prepare(folder)
    elif args.layouts:
        if (folder / "fixture").read_bytes() != b"shiro-proof-01":
            raise ValueError("Неизвестное происхождение входа")
        layouts.run(folder / "layouts", args.seed)
    else:
        result = {
            "client": client.verify(folder),
            "layouts": layouts.replay(folder / "layouts", args.seed),
        }
        path = folder / "verified.json"
        if path.exists():
            if json.loads(path.read_bytes()) != result:
                raise ValueError("Оценка не совпала с пересчётом")
        else:
            with path.open("x", encoding="utf8") as output:
                output.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        print(
            "Проверка клиента завершена. Блокировка подмены подтверждена.", flush=True
        )
        print(result["layouts"]["final"], flush=True)


if __name__ == "__main__":
    main()
