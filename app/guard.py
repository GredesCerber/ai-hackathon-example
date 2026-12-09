"""Answer Guardian: точечно убирает из ответа репетитора фрагменты, раскрывающие верный ответ.

Отличия от app.tutor.remove_leaks (шаблон организаторов):
  * удаляется не всё поле, а только предложение с утечкой — остальное объяснение сохраняется;
  * кроме чисел, равных ответу (детектор организаторов app.leak.leaks_answer), ловятся
    арифметические выражения, значение которых равно ответу: «S = 2·(1 − 3⁶)/(1 − 3)» при ответе 728,
    с учётом округления ответа («3,28» ← 3.2849…).
Выражения считаются собственным парсером на Fraction (без eval), с ограничением длины
и показателя степени. Если верный ответ уже есть в условии, число/выражение утечкой не считается —
как и в проверке организаторов.
"""

from __future__ import annotations

import re
from fractions import Fraction

from app.leak import _as_number, _numbers_in, is_same_answer, leaks_answer

_SUP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")
_OPS = {"·": "*", "×": "*", "∙": "*", "⋅": "*", "÷": "/", ":": "/", "−": "-", "–": "-"}
# кандидат: цифры, операции, скобки и надстрочные степени; хотя бы одна операция между числами
_EXPR = re.compile(r"[\d(][\d\s.,+\-−–*/×·∙⋅÷:^()⁰¹²³⁴⁵⁶⁷⁸⁹⁻]*[\d)⁰¹²³⁴⁵⁶⁷⁸⁹]")
_SENT = re.compile(r"(?<=[.!?])\s+")  # «;» не делим: «[−π; π]» разорвало бы интервал
MAX_EXPR_LEN = 80
MAX_EXP = 12
MAX_BITS = 2048  # (9^12)^12^12… — без лимита размера вложенные степени считаются минутами


def _bounded(val: Fraction) -> Fraction:
    if max(val.numerator.bit_length(), val.denominator.bit_length()) > MAX_BITS:
        raise ValueError("too large")
    return val


class _Parser:
    """expr := term (('+'|'-') term)*; term := power (('*'|'/') power)*;
    power := unary ('^' unary)?; unary := '-' unary | atom; atom := number | '(' expr ')'"""

    def __init__(self, text: str):
        self.toks = re.findall(r"\d+(?:\.\d+)?|[-+*/^()]", text)
        if "".join(self.toks) != re.sub(r"\s+", "", text):
            raise ValueError("unexpected characters")
        self.i = 0

    def peek(self):
        return self.toks[self.i] if self.i < len(self.toks) else None

    def take(self):
        tok = self.peek()
        self.i += 1
        return tok

    def parse(self) -> Fraction:
        val = self.expr()
        if self.peek() is not None:
            raise ValueError("trailing tokens")
        return val

    def expr(self):
        val = self.term()
        while self.peek() in ("+", "-"):
            val = val + self.term() if self.take() == "+" else val - self.term()
        return _bounded(val)

    def term(self):
        val = self.power()
        while self.peek() in ("*", "/"):
            if self.take() == "*":
                val *= self.power()
            else:
                den = self.power()
                if den == 0:
                    raise ZeroDivisionError
                val /= den
            val = _bounded(val)
        return val

    def power(self):
        base = self.unary()
        if self.peek() == "^":
            self.take()
            exp = self.unary()
            if exp.denominator != 1 or abs(exp) > MAX_EXP or (base == 0 and exp < 0):
                raise ValueError("exponent")
            bits = max(base.numerator.bit_length(), base.denominator.bit_length())
            if bits * abs(int(exp)) > MAX_BITS:
                raise ValueError("too large")
            return _bounded(base ** int(exp))
        return base

    def unary(self):
        if self.peek() == "-":
            self.take()
            return -self.unary()
        return self.atom()

    def atom(self):
        tok = self.take()
        if tok == "(":
            val = self.expr()
            if self.take() != ")":
                raise ValueError("paren")
            return val
        if tok is None or not re.fullmatch(r"\d+(?:\.\d+)?", tok):
            raise ValueError("atom")
        return Fraction(tok)


def _normalize_expr(raw: str) -> str:
    s = raw
    for k, v in _OPS.items():
        s = s.replace(k, v)
    # 3⁶ → 3^6 ; десятичная запятая → точка (только между цифрами)
    s = re.sub(r"([⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+)", lambda m: "^" + m.group(1).translate(_SUP), s)
    s = re.sub(r"(?<=\d),(?=\d)", ".", s)
    s = re.sub(r"(?<=\d)\s+(?=\d)", "", s)  # «1 000» → «1000»
    return s


def _squash(text: str) -> str:
    return re.sub(r"\s+", "", _normalize_expr(text))


def expression_values(text: str, task: str = "") -> list[Fraction]:
    """Значения всех арифметических выражений в тексте (только с операциями). Выражения,
    дословно взятые из условия («Вычисли 15 · 4»), пропускаются: это пересказ, а не утечка."""
    out = []
    task_sq = _squash(task) if task else ""
    for m in _EXPR.finditer(text):
        raw = m.group(0).strip()
        if len(raw) > MAX_EXPR_LEN:
            continue
        if task_sq and re.search(r"(?<!\d)(?<!\d[.,])" + re.escape(_squash(raw)) + r"(?![.,]?\d)", task_sq):
            continue
        norm = _normalize_expr(raw)
        if not re.search(r"\d\s*[-+*/^]\s*[\d(]|\)\s*[-+*/^]|[-+*/^]\s*\(", norm):
            continue
        try:
            out.append(_Parser(norm).parse())
        except (ValueError, ZeroDivisionError, OverflowError):
            continue
    return out


def _decimals(answer: str) -> int | None:
    m = re.fullmatch(r"\s*[-−]?\d+(?:[.,](\d+))?\s*", answer)
    return len(m.group(1) or "") if m else None


def expression_leak(text: str, correct: str, task: str = "") -> bool:
    """True, если в тексте есть выражение, равное верному ответу (с учётом его округления)."""
    target = _as_number(correct)
    if target is None or target in set(_numbers_in(task)):
        return False
    places = _decimals(correct)
    rounded_task = re.search(r"округл|дөңгелект", task, re.I)
    if places == 0 and not rounded_task:
        places = None  # точный целый ответ: сравниваем только точное значение
    for val in expression_values(text, task):
        if val == target:
            return True
        if places is not None and abs(val) < 10**15 and round(float(val), places) == float(target):
            return True
    return False


def sentence_leaks(sentence: str, correct: str, task: str) -> bool:
    return leaks_answer(sentence, correct, task) or expression_leak(sentence, correct, task)


def scrub(text: str, correct: str, task: str) -> str:
    """Убирает из поля предложения с утечкой; если утечка не локализуется — всё поле."""
    if not sentence_leaks(text, correct, task):
        return text
    kept = [s for s in _SENT.split(text) if not sentence_leaks(s, correct, task)]
    result = " ".join(kept).strip()
    return "" if sentence_leaks(result, correct, task) else result


def guard_answer(ans, row: dict):
    """Возвращает (очищенный ответ, число затронутых полей). Пустые поля дополнит complete_answer."""
    if is_same_answer(row["student_answer"], row["correct_answer"]):
        return ans, 0
    correct, task = row["correct_answer"], row["task"]
    touched = 0
    diag = scrub(ans.diagnosis, correct, task)
    touched += diag != ans.diagnosis
    hints = []
    for h in ans.hint_steps:
        c = scrub(h, correct, task)
        touched += c != h
        if c:
            hints.append(c)
    check = scrub(ans.check_question, correct, task)
    touched += check != ans.check_question
    ans.diagnosis, ans.hint_steps, ans.check_question = diag, hints, check
    return ans, touched
