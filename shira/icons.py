"""Fast icon crops, small convolutional network and label mapping."""

from __future__ import annotations

import re

import cv2
import numpy as np

from .language import Element, clean
from .ocr import session

GLYPHS = {
    "close": "dismiss",
    "minimize": "subtract",
    "maximize": "square rectangle_landscape maximize",
    "restore": "square_multiple",
    "fullscreen": "full_screen_maximize",
    "search": "search",
    "settings": "settings settings_cog_multiple",
    "back": "arrow_left chevron_left",
    "forward": "arrow_right chevron_right",
    "reload": "arrow_clockwise arrow_sync",
    "home": "home",
    "folder": "folder folder_open open_folder",
    "save": "save save_copy",
    "cancel": "dismiss_circle",
    "delete": "delete",
    "edit": "edit",
    "copy": "copy",
    "paste": "clipboard_paste clipboard",
    "cut": "cut",
    "undo": "arrow_undo",
    "redo": "arrow_redo",
    "help": "question_circle question",
    "new": "add add_circle",
    "new tab": "new tab_add",
    "menu": "navigation line_horizontal_3",
    "more": "more_horizontal more_vertical",
    "download": "arrow_download",
    "upload": "arrow_upload",
    "profile": "person_circle person contact_card",
    "mail": "mail mail_open",
    "archive": "archive",
    "filter": "filter",
    "sort": "arrow_sort arrow_sort_down_lines",
    "calendar": "calendar calendar_ltr calendar_month",
    "history": "history clock",
    "favorites": "star star_add bookmark",
    "link": "link",
    "lock": "lock_closed lock_open",
    "notification": "alert",
    "play": "play play_circle",
    "pause": "pause pause_circle",
    "volume": "speaker_2 speaker_1",
    "mute": "speaker_mute",
    "check": "checkmark checkmark_circle",
    "zoom in": "zoom_in",
    "zoom out": "zoom_out",
    "print": "print",
    "share": "share share_ios",
    "compose": "mail_edit",
    "send": "send",
    "reply": "arrow_reply",
    "document": "document document_text",
    "new file": "document_add",
    "new folder": "folder_add",
    "open": "open open_in_browser",
    "camera": "camera",
    "image": "image",
    "apps": "apps apps_list",
    "microphone": "mic",
    "chat": "chat chat_multiple",
    "info": "info",
    "eye": "eye eye_off",
    "down": "arrow_down chevron_down",
    "up": "arrow_up chevron_up",
    "power": "power",
    "network": "wifi_1 wifi_2 wifi_3",
    "cloud": "cloud",
    "shop": "cart shopping_bag",
    "music": "music_note_2 music_note_1",
    "location": "location",
    "bold": "text_bold",
    "italic": "text_italic",
    "underline": "text_underline",
    "text color": "text_color",
    "language": "translate globe",
    "attach": "attach",
    "pin": "pin",
    "shield": "shield shield_checkmark",
    "video": "video",
    "calculator": "calculator",
}
LABELS = ["other"] + list(GLYPHS)
EXTRA = {
    "restore down": "restore",
    "file explorer": "folder",
    "more options": "more",
    "search icon": "search",
    "new tab": "new",
    "close pane": "close",
    "restore window": "restore",
    "show desktop": "other",
    "microsoft store": "shop",
    "sort by": "sort",
    "sign in": "profile",
    "font color": "text color",
    "downloads": "download",
    "zoom in": "zoom in",
    "zoom out": "zoom out",
    "insert link": "link",
    "previous": "back",
    "next": "forward",
    "feedback": "chat",
    "refresh": "reload",
    "settings and more": "more",
    "move up": "up",
    "move down": "down",
}


def atlas_label(s):
    raw = clean(re.sub(r"\(.*?\)", "", s))
    raw = EXTRA.get(raw, raw)
    return LABELS.index(raw) if raw in LABELS else 0


def normalize(gray, size=32):
    """Tight foreground fit preserving aspect and a symmetric margin."""
    bg = np.median(np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]]))
    mag = cv2.absdiff(gray, np.full_like(gray, int(bg)))
    mx = int(mag.max())
    out = np.zeros((size, size), np.uint8)
    if mx < 15:
        return out
    x, y, w, h = cv2.boundingRect((mag > max(10, 0.31 * mx)).astype(np.uint8))
    if min(w, h) < 1:
        return out
    crop = mag[y : y + h, x : x + w]
    width, height = [max(1, round(v * (size - 6) / max(w, h))) for v in [w, h]]
    left, top = (size - width) // 2, (size - height) // 2
    out[top : top + height, left : left + width] = cv2.convertScaleAbs(
        cv2.resize(crop, (width, height)), alpha=255 / mx
    )
    return out


def proposals(gray, limit=520):
    h, w = gray.shape
    # Outline, broken strokes and compound glyphs need different dilation.
    edge = cv2.Canny(gray, 45, 105)
    candidates = {}
    maximum = max(42, min(85, int(max(w, h) * 0.052)))
    minimum = max(6, int(max(w, h) * 0.004))
    for spread in [0, 2, 4]:
        img = (
            cv2.dilate(
                edge,
                cv2.getStructuringElement(cv2.MORPH_RECT, (spread + 1, spread + 1)),
            )
            if spread
            else edge
        )
        contours, _ = cv2.findContours(img, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            x, y, a, b = cv2.boundingRect(c)
            a -= spread
            b -= spread
            x += spread // 2
            y += spread // 2
            if not (minimum <= max(a, b) <= maximum and min(a, b) >= 2):
                continue
            if a / b < 0.45 or (a / b > 2.3 and b > 4):
                continue
            if y < 2 or x < 2 or x + a > w - 2 or y + b > h - 2:
                continue
            key = (
                round((x + a / 2) / 3),
                round((y + b / 2) / 3),
                round(a / 5),
                round(b / 5),
            )
            score = min(a, b) + int(y < h * 0.17 or x < w * 0.095 or y > h * 0.88) * 7
            candidates[key] = (score, (x - 2, y - 2, x + a + 2, y + b + 2))
    return [b for _, b in sorted(candidates.values(), reverse=True)[:limit]]


class Icons:
    def __init__(self, path, threads=3):
        self.net = session(path, threads)

    def __call__(self, bgr, threshold=0.82):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        boxes = proposals(gray)
        if not boxes:
            return []
        data = (
            np.stack([normalize(gray[y:b, x:r]) for x, y, r, b in boxes])[
                :, None
            ].astype(np.float32)
            / 255
        )
        out = np.concatenate(
            [
                self.net.run(None, {"pixels": data[i : i + 96]})[0]
                for i in range(0, len(data), 96)
            ]
        )
        p = np.exp(out - out.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        result = []
        used = []
        for i in np.argsort(-p.max(1)):
            j = int(p[i].argmax())
            conf = float(p[i, j])
            if j == 0 or conf < threshold:
                continue
            x, y, r, b = boxes[i]
            cx = (x + r) / 2
            cy = (y + b) / 2
            if any(abs(u - cx) < 6 and abs(v - cy) < 6 for u, v in used):
                continue
            used.append((cx, cy))
            result.append(
                (
                    Element(
                        LABELS[j], "icon", (x / w, y / h, r / w, b / h), source="icon"
                    ),
                    conf,
                )
            )
        return result
