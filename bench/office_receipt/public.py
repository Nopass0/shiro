"""Воспроизводимый поток одной открытой выборки без хранения изображений.

Эталон читается оценщиком. Распознающий код получает одни пиксели без
размеченного прямоугольника, подписи магазина, номера или суммы.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import PurePosixPath
from urllib.parse import quote

import requests

from integrations.office.proof import cents

MODEL = "cdek-ocr/receipt-ocr-ru"
REVISION = "50a7383534b3fe498c49eff9e7bb35b20f300eba"
SOURCE = f"https://huggingface.co/datasets/{MODEL}/resolve/{REVISION}/"
SPLITS = {
    "train": "9f95e02dee1562e21af6bd218c0f9e31ea3df991f4fa62709cc84e8730d09922",
    "validation": "be4bdb9f10ae1e602509f89de15c3fa5c3ded4c471d61ca8c3b47a2d6153a7d3",
    "test": "b5f31ef107714234ad3c7f2d2ebf9201ae2341e8d66e58969f3297fc472dca0f",
}


def fetch(http, path, limit):
    with http.get(SOURCE + quote(path, safe="/"), stream=True, timeout=(7, 20)) as r:
        if r.status_code != 200 or not r.url.startswith("https://"):
            raise ValueError("Нет записи")
        data = bytearray()
        for buf in r.iter_content(chunk_size=1 << 16):
            if len(data) + len(buf) > limit:
                raise ValueError("Превышен объём")
            data.extend(buf)
        return bytes(data)


def documents(split, first=0, count=0):
    with requests.Session() as http:
        data = fetch(http, f"annotations/{split}.jsonl", 2 << 20)
        if hashlib.sha256(data).hexdigest() != SPLITS[split]:
            raise ValueError("Набор разметки обновился")
        total = used = 0
        for row in data.splitlines():
            r = json.loads(row)
            tag = (r.get("total") or {}).get("text")
            if not isinstance(tag, str):
                continue
            tag = re.sub(r"\s+РУБ\.?$", "", tag.strip().upper())
            if re.fullmatch(r"[1-9][0-9]{0,12}", tag):
                tag += ".00"
            value = cents(tag)
            if value is None:
                continue
            name = PurePosixPath(r.get("image", ""))
            if (
                name.parts[:2] != ("images", split)
                or len(name.parts) != 3
                or name.suffix.lower() not in (".jpg", ".jpeg", ".png")
            ):
                raise ValueError("Вне источника")
            total += 1
            if total <= first:
                continue
            if count and total > first + count:
                break
            raw = None
            for _ in range(2):
                try:
                    raw = fetch(http, name.as_posix(), min(8 << 20, (256 << 20) - used))
                except (requests.RequestException, ValueError):
                    continue
                used += len(raw)
                break
            yield raw, value
