"""Grounded pointer and keyboard actions within one test page, never the host."""

from __future__ import annotations

import math
import operator
from collections import Counter
from time import perf_counter
from urllib.parse import urlsplit

from .session import VIEWS

# Clip an element to the viewport and all scrolling parents. No DOM changes.
BOUNDS = """el => {
  const r = el.getBoundingClientRect();
  let x = Math.max(r.left, 0), y = Math.max(r.top, 0);
  let right = Math.min(r.right, innerWidth), bottom = Math.min(r.bottom, innerHeight);
  for (let p=el.parentElement; p; p=p.parentElement) {
    const st=getComputedStyle(p);
    if (st.overflowX==='visible' && st.overflowY==='visible') continue;
    const box=p.getBoundingClientRect();
    if(st.overflowX!=='visible') {
      x=Math.max(x, box.left+p.clientLeft);
      right=Math.min(right,box.left+p.clientLeft+p.clientWidth);
    }
    if(st.overflowY!=='visible') {
      y=Math.max(y, box.top+p.clientTop);
      bottom=Math.min(bottom,box.top+p.clientTop+p.clientHeight);
    }
  }
  return [Math.ceil(x),Math.ceil(y),Math.floor(right),Math.floor(bottom)];
}"""
POINT = """(el,[x,y]) => {
   const target=document.elementFromPoint(x,y);
   return !!target && (el===target || el.contains(target)) && !el.disabled;
}"""
VISIBLE_ROWS = """(nodes, area) => {
    const container = document.querySelector(area);
    const r = container.getBoundingClientRect();
    const maxY = Math.min(innerHeight,r.top+container.clientTop+container.clientHeight);
    const out=[];
    nodes.forEach((node,i)=>{
        const b=node.getBoundingClientRect();
        if (b.height>1 && b.top>=r.top && b.bottom<=maxY+0.5)
            out.push([i,node.innerText.replaceAll('\\n',' ')]);
    });
    return out;
}"""


class Miss(RuntimeError):
    pass


def require(ok, text):
    if not ok:
        raise Miss(text)


class Actions:
    def __init__(self, page, base, recorder, policy, scroll_policy, errors):
        self.page = page
        self.base = base
        self.recorder = recorder
        self.policy = policy
        self.scroll_policy = scroll_policy
        self.errors = errors
        self.counts = Counter()
        self.goals = []
        self.policy_ms = []
        self.valid_points = 0
        self.views = []
        self.transitions = 0
        self.current = ""

    def verify_page(self, path=None):
        actual = self.page.url
        require(not self.errors, "Ошибка страницы или запрос за пределы стенда.")
        require(
            actual.startswith(self.base + "/") and urlsplit(actual).path in VIEWS,
            "Вне тестовой страницы.",
        )
        if path:
            require(actual == self.base + path, f"Не открылся раздел {path}.")
            self.views.append(path)

    def box(self, node):
        left, top, right, bottom = node.evaluate(BOUNDS)
        require(
            right - left >= 5 and bottom - top >= 5, "Цель скрыта, нужна прокрутка."
        )
        return left, top, right - left, bottom - top

    def capture(self, goal, action, point=None, box=None, value=None):
        self.verify_page()
        self.current = goal
        self.page.mouse.move(2, 2)
        pixels = self.page.screenshot(type="png", caret="hide", animations="disabled")
        size = self.page.viewport_size
        self.recorder.emit(
            pixels,
            size["width"],
            size["height"],
            goal,
            action,
            point=point,
            box=box,
            value=value,
        )
        self.counts[action] += 1
        self.goals.append(goal)
        return pixels

    def target(self, node, goal, scroll=None):
        self.current = goal
        box = self.box(node)
        x, y, w, h = box
        point = x + w // 2, y + h // 2
        require(node.evaluate(POINT, list(point)), "Контроль закрыт другим элементом.")
        action = "scroll" if scroll is not None else "click"
        image = self.capture(goal, action, point, box, scroll)
        if self.policy is not None and (scroll is None or self.scroll_policy):
            start = perf_counter()
            proposed = self.policy(image, goal)
            self.policy_ms.append(round((perf_counter() - start) * 1000, 3))
            require(proposed is not None, "Политика воздержалась от действия.")
            try:
                a, b = proposed
                if isinstance(a, bool) or isinstance(b, bool):
                    raise TypeError
                i, j = operator.index(a), operator.index(b)
            except (ValueError, TypeError, OverflowError) as exc:
                raise Miss(
                    "Политика должна вернуть целые координаты или None."
                ) from exc
            require(
                x <= i < x + w and y <= j < y + h,
                "Выбранная точка не попала в нужную область.",
            )
            point = i, j
        self.verify_page()
        require(
            node.evaluate(POINT, list(point)),
            "Точка больше не соответствует видимому элементу.",
        )
        self.valid_points += 1
        return point

    def click(self, node, goal, to=None):
        point = self.target(node, goal)
        if to:
            with self.page.expect_navigation(wait_until="load", timeout=6000) as event:
                self.page.mouse.click(*point)
            response = event.value
            require(response and response.ok, "Форма отклонена сервером.")
            self.verify_page(to)
            self.transitions += 1
        else:
            self.page.mouse.click(*point)
            self.verify_page()

    def key(self, key, goal):
        require(
            key in {"ArrowRight", "ArrowLeft", "Enter", "Space", "Tab", "/"},
            "Неизвестная клавиша.",
        )
        self.capture(goal, "key", value=key)
        self.page.keyboard.press(key)
        self.verify_page()

    def write(self, field, text, what):
        require(
            field.evaluate("el => document.activeElement===el"), "Ввод не в том поле."
        )
        require(not field.input_value(), "Поле уже заполнено.")
        self.capture(f"Введи {what} «{text}».", "type", value=text)
        self.page.keyboard.insert_text(text)
        require(field.input_value() == text, "Введённый текст отличается от заданного.")

    def scroll(self, node, goal, dy=None):
        if dy is None:
            dy = max(36, math.floor(self.box(node)[3] * 0.63))
        point = self.target(node, goal, scroll=dy)
        old = node.evaluate("el=>el.scrollTop")
        self.page.mouse.move(*point)
        self.page.mouse.wheel(0, dy)
        changed = node.evaluate(
            """async (node,old)=>{
           for(let n=0;n<25;n++) {
              await new Promise(requestAnimationFrame);
              if(node.scrollTop!==old) {
                  await new Promise(requestAnimationFrame);
                  return node.scrollTop;
              }
           }
           return node.scrollTop;
        }""",
            old,
        )
        require((changed - old) * dy > 0, "Прокрутка не изменила видимую область.")

    def locate_row(self, area, rows, condition, goal):
        container = self.page.locator(area)
        entries = self.page.locator(rows)
        for _ in range(25):
            visible = entries.evaluate_all(VISIBLE_ROWS, area)
            for index, text in visible:
                if condition(text):
                    return entries.nth(index)
            self.scroll(container, goal)
        raise Miss("После прокрутки подходящая строка не найдена.")

    def button(self, text, goal=None, to=None):
        self.click(
            self.page.get_by_role("button", name=text, exact=True),
            goal or f"Нажми «{text}».",
            to,
        )

    def link(self, text, goal, to):
        self.click(self.page.get_by_role("link", name=text, exact=True), goal, to)

    def select(self, text, goal):
        label = self.page.locator("label").filter(
            has=self.page.get_by_text(text, exact=True)
        )
        self.click(label, goal)
        require(label.locator("input").is_checked(), "Параметр не выбран.")

    def field(self, name, text, caption):
        field = self.page.get_by_label(name, exact=True)
        self.click(field, f"Выбери поле «{name}».")
        self.write(field, text, caption)
