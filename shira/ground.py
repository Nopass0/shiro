"""Read-only observations and target ranking for one user-selected window."""

from __future__ import annotations

import base64
import re
import struct
from dataclasses import dataclass

import numpy as np

from .goals import order_of
from .language import QUOTES, ROLES, SIDE, Element, clean, matrix, view, words
from .memory import sensitive
from .plan_tokens import Focus, Goal, Order, Ref, Scene
from .skills import dangerous, printable

BROWSERS = {
    "chrome.exe",
    "msedge.exe",
    "firefox.exe",
    "opera.exe",
    "browser.exe",
    "brave.exe",
    "vivaldi.exe",
}
BLOCKED = re.compile(
    r"powershell|pwsh|cmd\.|conhost|terminal|ssh\.|openssh|wsl\.|bash\.|mintty|"
    r"regedit|credential|keepass|bitwarden|1password|password|taskmgr|mmc\.|"
    r"mstsc|teamviewer|anydesk|msra\.|rundll|consent\.|logonui|processhacker|"
    r"procexp|putty|wezterm|alacritty|taskschd|consolewindowclass|cascadia_hosting_window_class|"
    r"progman|workerw|shell_traywnd",
    re.IGNORECASE,
)
LOGIN = re.compile(
    r"\b(?:парол\w*|вход в (?:почту|аккаунт|систему|учетную запись)|введите код|"
    r"подтверждение входа|проверка личности|авторизация|password|passcode|sign in to|"
    r"log in to|verification code|authenticate)\b"
)
MAIL = re.compile(r"\b(?:почт[аеыу]|входящие|gmail|mail|outlook|inbox)\b")
NAMES = {
    Ref.INBOX: "входящие",
    Ref.SORT: "сортировка",
    Ref.DATE: "по дате",
    Ref.SENDER: "по отправителю",
    Ref.UNREAD: "сначала непрочитанные",
    Ref.SEARCH: "поиск в почте",
    Ref.NEW_DRAFT: "создать письмо",
    Ref.BODY: "текст сообщения",
}
ALIASES = {
    "message body": "message",
    "body": "message",
    "тело письма": "message",
    "текст письма": "message",
    "содержимое сообщения": "message",
    "область редактирования": "message",
    "message content": "message",
    "new mail": "compose",
    "new message": "compose",
    "написать письмо": "compose",
    "новое сообщение": "compose",
    "создать сообщение": "compose",
    "сортировать по": "sort",
    "сортировка писем": "sort",
    "sort messages": "sort",
    "sort by date": "date",
    "by date": "date",
    "по времени": "date",
    "by sender": "sender",
    "from": "sender",
    "сначала непрочитанные письма": "unread",
    "поиск писем": "search",
    "поиск по почте": "search",
    "поиск в сообщениях": "search",
    "search messages": "search",
}
ROLE_NAMES = {
    "button": "кнопка",
    "entry": "поле",
    "link": "ссылка",
    "menu": "меню",
    "list": "строка",
    "tab": "вкладка",
    "check": "переключатель",
    "icon": "значок",
    "text": "надпись",
    "other": "элемент",
    "window": "окно",
}


def checkpoint(cancel):
    if cancel():
        raise InterruptedError


def canonical(label):
    raw = re.sub(r"^(входящие|inbox) \d+$", r"\1", clean(label))
    # Screen captions shouldn't outlive this observation in the training LRU.
    return ALIASES.get(raw) or " ".join(words.__wrapped__(raw))


def correction_scope(app, target):
    # Memory hashes this string. A preference for one label must never select a
    # different ambiguous control in the same app.
    return app + " " + (canonical(target) or clean(target))


def _keywords(key):
    # Directional phrases and generic verbs alone are too broad for a match.
    return {
        w
        for w in key.split()
        if len(w) >= 3
        and w
        not in {
            "the",
            "and",
            "for",
            "open",
            "view",
            "check",
            "adjust",
            "this",
            "нажми",
            "покажи",
            "кнопку",
            "это",
            "этот",
            "здесь",
            "окно",
        }
    }


def center(e):
    x, y, r, b = e.box
    return [(x + r) / 2, (y + b) / 2]


def description(e, precision=False):
    x, y = center(e)
    row = "сверху" if y < 0.35 else "снизу" if y > 0.65 else "посередине"
    col = "слева" if x < 0.35 else "справа" if x > 0.65 else "по центру"
    hint = " (по снимку)" if e.source not in ("uia", "win32") else ""
    if precision:
        hint += f" · {x:.0%} слева, {y:.0%} сверху"
    return f"{ROLE_NAMES.get(e.role, 'элемент')} «{e.label[:85]}», {row} {col}{hint}"


def _valid_node(n):
    if not isinstance(n, dict):
        return False
    box = n.get("box")
    return (
        n.get("source") in ("uia", "win32")
        and n.get("role") in ROLES
        and n.get("sensitive") is False
        and printable(n.get("label"))
        and len(n["label"]) <= 256
        and isinstance(box, (tuple, list))
        and len(box) == 4
        and all(type(a) in (int, float) and 0 <= a <= 1 for a in box)
        and box[0] < box[2]
        and box[1] < box[3]
    )


@dataclass(frozen=True)
class Observation:
    key: tuple = ()
    scene: Scene = Scene.NONE
    focus: Focus = Focus.NONE
    nodes: tuple = ()
    pixels: bool = False
    signature: int = 0
    order: Order = Order.NONE
    provider: str = ""
    risky: bool = False
    calculator: bool = False
    editor_checked: str = ""
    field_checked: bool = False

    @property
    def app(self):
        return self.key[2] if self.key else ""

    @property
    def protected(self):
        return self.scene == Scene.LOGIN or self.focus == Focus.PROTECTED

    def describe(self, target=""):
        if self.protected:
            return "Вход и защищённые поля оставлю тебе."
        nodes = [n for n in self.nodes if n.enabled and n.label]
        if target:
            nodes = [n for n in nodes if canonical(n.label) == canonical(target)]
        nodes.sort(key=lambda n: (n.role in ("text", "other"), n.box[1], n.box[0]))
        if not nodes:
            return "В выбранном окне подходящих элементов не видно."
        parts = [description(n) for n in nodes[:8]]
        return f"В окне {self.app} вижу " + ". ".join(parts) + "."


def _scene(app, title, nodes):
    labels = [clean(n.label) for n in nodes if n.enabled]
    tags = {canonical(label) for label in labels}
    order = Order.NONE
    if app == "notepad.exe":
        return Scene.EDITOR, order
    if app == "explorer.exe":
        return Scene.FILES, order
    if (
        app in ("outlook.exe", "olk.exe", "hxoutlook.exe")
        or MAIL.search(title)
        or ("inbox" in tags and tags & {"compose", "drafts", "sent", "sort"})
    ):
        for label in labels:
            if re.match(
                r"^(?:сортиров\w*|отсортиров\w*|sort(?:ed)? by|порядок)\b", label
            ):
                order = order_of(label) or order
        if len(tags & {"date", "sender", "unread"}) >= 2 and any(
            (n.role in ("menu", "check", "button", "list") or n.source == "ocr")
            and canonical(n.label) in ("date", "sender", "unread")
            for n in nodes
        ):
            return Scene.SORT, order
        if any(n.role == "entry" and canonical(n.label) == "message" for n in nodes):
            return Scene.DRAFT, order
        if re.search(r"\b(?:результаты поиска|search results)\b", title):
            return Scene.MAIL, order
        if re.search(r"\b(?:входящие|inbox)\b", title) or "sort" in tags or order:
            return Scene.INBOX, order
        return Scene.MAIL, order
    if app in BROWSERS:
        return Scene.BROWSER, order
    return Scene.WINDOW, order


class Ground:
    def __init__(self, models, base, policy, memory):
        self.models, self.base = models, base
        self.policy, self.memory = policy, memory
        self.vision = None

    def _vision(self, pixels, cancel):
        """Decode Rust's bounded PNG, cut OCR work at batch boundaries on stop."""
        if not isinstance(pixels, str) or len(pixels) > 10_666_668:
            raise ValueError("Некорректный размер кадра.")
        try:
            raw = base64.b64decode(pixels, validate=True)
        except ValueError as exc:
            raise ValueError("Нужен свежий снимок выбранного окна.") from exc
        if (
            len(raw) < 33
            or raw[:8] != b"\x89PNG\r\n\x1a\n"
            or raw[12:16] != b"IHDR"
            or not all(0 < d <= 1700 for d in struct.unpack(">II", raw[16:24]))
        ):
            raise ValueError("Нужен свежий снимок выбранного окна.")
        import cv2

        from .detector import Detector, fuse
        from .icons import Icons
        from .ocr import OCR
        from .roles import Roles

        cv2.setNumThreads(1)
        image = cv2.imdecode(
            np.frombuffer(raw, np.uint8),
            cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION,
        )
        if image is None:
            raise ValueError("Не удалось прочесть снимок окна.")
        if self.vision is None:
            self.vision = (
                OCR(self.base, threads=1),
                Roles(self.models / "roles.onnx", threads=1),
                Detector(self.models / "detector.onnx", threads=1),
                Icons(self.models / "icons.onnx", threads=1),
            )
        ocr, roles, detector, icons = self.vision
        checkpoint(cancel)
        h, w = image.shape[:2]
        boxes = ocr.detect(image)
        labels = []
        for i in range(0, len(boxes), 10):
            checkpoint(cancel)
            batch = boxes[i : i + 10]
            for (x, y, r, b), (text, conf) in zip(batch, ocr.read(image, batch)):
                if text and conf > 0.58 and len(text) <= 170 and printable(text):
                    labels.append(
                        Element(
                            text, "text", (x / w, y / h, r / w, b / h), source="ocr"
                        )
                    )
        checkpoint(cancel)
        named = roles.refine(image, labels)
        regions = detector(image)
        # Anonymous boxes are hints for OCR roles. They are never click targets.
        merged = [n for n in fuse(named, regions) if n.label]
        checkpoint(cancel)
        merged.extend(n for n, _ in icons(image, threshold=0.91))
        checkpoint(cancel)
        return merged

    def observe(self, screen, cancel):
        checkpoint(cancel)
        if screen is None:
            return Observation()
        if type(screen) is not dict or type(screen.get("win")) is not dict:
            raise ValueError("Выбери одно окно и обнови снимок.")
        win = screen["win"]
        app, klass = win.get("app"), win.get("class", "")
        rect = win.get("rect")
        if (
            not printable(app)
            or not app
            or not printable(klass)
            or BLOCKED.search(app + " " + klass)
            or any(
                type(win.get(k)) is not int or win[k] <= 0 for k in ("handle", "pid")
            )
            or not isinstance(rect, (tuple, list))
            or len(rect) != 4
            or any(type(v) is not int for v in rect)
            or any(not 8 <= rect[i + 2] - rect[i] <= 16384 for i in (0, 1))
        ):
            raise ValueError("Это окно недоступно для управления.")
        key = win["handle"], win["pid"], app.casefold(), klass
        focus = {
            "edit": Focus.EDIT,
            "search": Focus.SEARCH,
            "subject": Focus.SUBJECT,
            "none": Focus.NONE,
        }.get(str(screen.get("focus", "none")), Focus.PROTECTED)
        title = clean(str(win.get("title", ""))[:512])
        raw = screen.get("nodes", [])
        if not isinstance(raw, list) or len(raw) > 700:
            raise ValueError("Обнови список элементов окна.")
        locked = Observation(key, Scene.LOGIN, Focus.PROTECTED)
        if (
            screen.get("protected") is not False
            or focus == Focus.PROTECTED
            or LOGIN.search(title)
            or re.match(r"^(?:войти|вход|sign in|log in|login)\b", title)
            or any(isinstance(n, dict) and n.get("sensitive") for n in raw)
        ):
            return locked
        nodes = [
            Element(
                n["label"],
                n["role"],
                tuple(n["box"]),
                n.get("enabled") is True,
                source=n["source"],
            )
            for n in raw
            if _valid_node(n)
        ]
        if any(LOGIN.search(clean(n.label)) for n in nodes):
            return locked
        pixels = screen.get("pixels")
        if pixels is not None:
            for n in self._vision(pixels, cancel):
                if LOGIN.search(clean(n.label)):
                    return locked
                x, y = center(n)
                # UIA also calls a document spanning the viewport an entry.
                # Its box must not suppress all OCR children. Disabled and
                # dangerous controls always take precedence over visual guesses.
                if not any(
                    m.box[0] <= x <= m.box[2]
                    and m.box[1] <= y <= m.box[3]
                    and (
                        not m.enabled
                        or dangerous(m.label)
                        or (
                            m.role not in ("list", "other", "window")
                            and not (
                                m.source in ("uia", "win32")
                                and m.role in ("text", "entry")
                                and (m.box[2] - m.box[0]) * (m.box[3] - m.box[1]) > 0.2
                            )
                        )
                    )
                    for m in nodes
                ):
                    nodes.append(n)
        usable = tuple(n for n in nodes if not sensitive(n.label))
        scene, order = _scene(key[2], title, usable)
        provider = ""
        if "gmail" in title.split():
            provider = "gmail"
        elif "outlook" in title.split() or key[2] in ("outlook.exe", "olk.exe"):
            provider = "outlook"
        risky = dangerous(title) or any(
            n.role in ("text", "other") and dangerous(n.label) for n in nodes
        )
        calculator = key[2] in ("calc.exe", "calculator.exe", "calculatorapp.exe") or (
            key[2] == "applicationframehost.exe"
            and klass == "ApplicationFrameWindow"
            and title in ("калькулятор", "calculator")
        )
        # This field exists only on the host's post-action receipt. A matching
        # label, visible text or OCR token is never interpreted as a receipt.
        proof = screen.get("editor_checked")
        if not (
            app.casefold() == "notepad.exe"
            and klass.casefold() == "notepad"
            and focus == Focus.EDIT
            and proof in ("typed", "saved", "unchanged")
        ):
            proof = ""
        checkpoint(cancel)
        return Observation(
            key,
            scene,
            focus,
            usable,
            pixels is not None,
            hash((title, focus, usable)),
            order,
            provider,
            risky,
            calculator,
            proof,
            focus in (Focus.EDIT, Focus.SEARCH)
            and screen.get("field_checked") is True
            and screen.get("via") == "UI Automation",
        )

    def rank(self, obs, goal, step, target, command):
        """The policy can only rerank compatible, visible, safe candidates."""
        if not target or dangerous(target) or obs.protected:
            return []
        command = QUOTES.sub(" ", command)
        side_words = {w for group in SIDE.values() for w in group}
        query = clean(target)
        if not any(clean(n.label) == query for n in obs.nodes):
            query = " ".join(w for w in query.split() if w not in side_words)
        key = canonical(query)
        wanted = _keywords(key)
        if not query:
            return []
        candidates = []
        blocked = [
            m.box
            for m in obs.nodes
            if m.role in ("button", "link", "menu", "check", "entry")
            and (not m.enabled or dangerous(m.label))
        ]
        for n in obs.nodes:
            if not n.enabled or not n.label or dangerous(n.label):
                continue
            if (
                goal == Goal.TYPE or step.ref in (Ref.BODY, Ref.SEARCH)
            ) and n.role != "entry":
                continue
            if step.ref != Ref.TARGET and n.role == "text" and n.source != "ocr":
                continue
            label = clean(n.label)
            label_key = canonical(label)
            exact = query == label or bool(key and key == label_key)
            # The learned pointer can rank partial matches for a user choice.
            # No partial match, even a single one, becomes a click directly.
            found = _keywords(label_key)
            common = wanted & found
            partial = (
                step.ref == Ref.TARGET
                and common
                and 2 * len(common) >= min(len(found), len(wanted))
                and len(label) <= max(90, len(query))
            )
            if not exact and not partial:
                continue
            x, y = center(n)
            if any(l <= x <= r and t <= y <= b for l, t, r, b in blocked):
                continue
            if any(old.label == n.label and old.box == n.box for old, _ in candidates):
                continue
            candidates.append((n, exact))
        if not candidates:
            return []
        if any(exact for _, exact in candidates):
            candidates = [(n, exact) for n, exact in candidates if exact]
        try:
            x = matrix(query, [n for n, _ in candidates], command)
            logits = self.policy.rank(x)
        finally:
            # language.features uses small process-local LRUs for offline training.
            view.cache_clear()
            words.cache_clear()
        values = []
        ordered = sorted((n for n, _ in candidates), key=lambda n: (n.box[1], n.box[0]))
        positions = {node: i for i, node in enumerate(ordered)}
        for (n, exact), logit in zip(candidates, logits):
            # Coarse position bins support left/right corrections without storing
            # captions, window ids, exact coordinates or screen contents.
            vec = _preference(n, positions[n])
            base = float(np.tanh(logit / 10)) * 0.35 + float(exact)
            if n.source in ("uia", "win32"):
                base += 0.15
            values.append(Candidate(n, exact, vec, base))
        bias = self.memory.bias(
            correction_scope(obs.app, target), goal, len(values[0].feature)
        )
        values.sort(key=lambda v: v.base + float(v.feature @ bias), reverse=True)
        top = values[0]
        learned = (
            len(values) >= 2 and float((top.feature - values[1].feature) @ bias) > 0.45
        )
        if len(values) >= 2:
            for side, options in SIDE.items():
                if set(clean(command).split()) & set(options):
                    axis = 0 if side in ("left", "right") else 1
                    values.sort(
                        key=lambda v: center(v.node)[axis],
                        reverse=side in ("right", "bottom"),
                    )
                    a, b = values[:2]
                    if (
                        a.exact
                        and abs(center(a.node)[axis] - center(b.node)[axis]) > 0.04
                    ):
                        return [a]
                    return values[:8]
        if top.exact and (len(values) == 1 or learned):
            return [top]
        return values[:8]


@dataclass(frozen=True)
class Candidate:
    node: Element
    exact: bool
    feature: np.ndarray
    base: float


def _preference(node, ordinal):
    x, y = center(node)
    vec = np.zeros(len(ROLES) + 18, dtype=np.float32)
    vec[ROLES.index(node.role)] = 1.0
    vec[len(ROLES) + 3 * min(2, int(y * 3)) + min(2, int(x * 3))] = 1.0
    vec[len(ROLES) + 9 + min(ordinal, 7)] = 1.0
    vec[-1] = node.source in ("uia", "win32")
    return vec
