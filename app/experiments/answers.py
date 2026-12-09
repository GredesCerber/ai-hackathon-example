"""Conservative answer equivalence and additional leak diagnostics."""

import re
import unicodedata
from fractions import Fraction

from app.leak import leaks_answer

SIGNS = str.maketrans({"−": "-", "–": "-", "⁄": "/", "∕": "/", "，": ","})
DECIMAL = r"[+\-]?(?:\d+(?:[.,]\d+)?|[.,]\d+)(?:[eE][+\-]?\d{1,3})?"
NUMBER = rf"(?:{DECIMAL})(?:\s*/\s*{DECIMAL})?"
TOKEN = re.compile(rf"(?<![\w.,]){NUMBER}(?!\w|[.,]\d)")
QUANTITY = re.compile(
    rf"(?P<value>{NUMBER})\s*(?P<unit>км/ч|м/с|м/с²|кг|г|м|см|мм|с|мин|кдж|дж|кбайт|%|°)?",
    re.IGNORECASE,
)
CONCLUSION = re.compile(r"(?:верный ответ|правильный ответ|итог(?:овый ответ)?|дұрыс жауап|соңғы жауап)"
                        r"\s*[:=—-]\s*", re.IGNORECASE)


def text_key(text):
    return " ".join(unicodedata.normalize("NFC", text).translate(SIGNS).casefold().split())


def quantity(text):
    value = text_key(text)
    found = QUANTITY.fullmatch(value)
    if not found or len(found["value"]) > 64:
        return None
    parts = found["value"].replace(",", ".").replace(" ", "").split("/")
    try:
        result = Fraction(parts[0])
        if len(parts) == 2:
            result /= Fraction(parts[1])
        return result, found["unit"]
    except (ValueError, ZeroDivisionError):
        return None


def equivalent(left, right, *, symbolic=False):
    if text_key(left) == text_key(right):
        return True
    if symbolic:
        return False
    a, b = quantity(left), quantity(right)
    return bool(a and b and a[0] == b[0] and (a[1] == b[1] or None in (a[1], b[1])))


def _mentions(text, expected, symbolic):
    text = text_key(text)
    if quantity(expected) and not symbolic:
        return any(equivalent(m.group(), expected) for m in TOKEN.finditer(text))
    key = text_key(expected)
    return bool(key and re.search(rf"(?<!\w){re.escape(key)}(?!\w)", text))


def leak_findings(text, expected, task, *, symbolic=False):
    """Return evidence levels for offline comparison and targeted filtering."""
    findings = []
    if leaks_answer(text, expected, task):
        findings.append("organizer_detector")
    if _mentions(text, expected, symbolic) and not _mentions(task, expected, symbolic):
        findings.append("equivalent_answer")
    if any(_mentions(text[match.end():].splitlines()[0][:96], expected, symbolic)
           for match in CONCLUSION.finditer(text) if text[match.end():]):
        findings.append("explicit_answer_conclusion")
    return findings
