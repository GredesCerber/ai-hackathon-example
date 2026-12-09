"""Достраивает оборванный JSON-ответ модели до валидного: то, что модель успела сгенерировать
к дедлайну, не выбрасывается. Недостающие поля потом дополняет app.tutor.complete_answer.

Под JSON Schema llama-server текст всегда — префикс валидного объекта, поэтому достаточно:
закрыть строку (обрезав её до последнего законченного предложения/слова), закрыть скобки,
а если обрыв пришёлся на ключ или пустое значение — откатиться к последней запятой.
"""

from __future__ import annotations

import json
import re


def _scan(s: str):
    """Состояние после префикса: стек скобок, внутри ли строки, позиции запятых вне строк."""
    stack, in_str, esc, commas = [], False, False, []
    for i, ch in enumerate(s):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append(ch)
        elif ch in "}]" and stack:
            stack.pop()
        elif ch == ",":
            commas.append(i)
    return stack, in_str, esc, commas


def _trim_open_string(s: str, in_array: bool) -> str:
    """Обрывает незакрытую строку на конце предложения. Без законченного предложения обрывок
    подсказки выбрасывается целиком («Жалпы масса = концентрация» — уже неверное утверждение),
    а обрывок диагноза/вопроса оставляется по границе слова, только если он не короче 40 символов."""
    start = s.rfind('"') + 1
    body = s[start:]
    m = list(re.finditer(r"[.!?](?=\s|$)", body))
    if m and m[-1].end() >= 20:
        body = body[:m[-1].end()]
    elif not in_array and len(body) >= 40 and " " in body:
        body = body[:body.rfind(" ")].rstrip(" ,;:—-")
    else:
        return s[:start - 1]  # без открывающей кавычки: значение выброшено
    if body.endswith("\\"):
        body = body[:-1]
    return s[:start] + body + '"'


def _close(s: str) -> str:
    stack, in_str, esc, _ = _scan(s)
    if in_str:
        s = _trim_open_string(s[:-1] if esc else s, bool(stack) and stack[-1] == "[")
        stack = _scan(s)[0]
    s = s.rstrip().rstrip(",")
    return s + "".join("}" if b == "{" else "]" for b in reversed(stack))


def salvage_json(prefix: str) -> dict | None:
    s = prefix.strip()
    if not s.startswith("{"):
        return None
    for _ in range(12):
        try:
            data = json.loads(_close(s))
            return data if isinstance(data, dict) and data else None
        except json.JSONDecodeError:
            commas = _scan(s)[3]
            if not commas:
                return None
            s = s[:commas[-1]]
    return None
