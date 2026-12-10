"""Тесты Answer Guardian v2: python3 -m unittest discover -s tests -t ."""

import unittest

from app.guard import expression_leak, expression_values, guard_answer, scrub
from app.tutor import TutorAnswer

ROW = {"language": "ru", "subject": "math", "task": "Найдите сумму первых 6 членов прогрессии: a1 = 2, q = 3.",
       "correct_answer": "728", "student_answer": "2186"}


class Expressions(unittest.TestCase):
    def test_values(self):
        self.assertEqual(expression_values("S = 2·(1 − 3⁶)/(1 − 3)"), [728])
        self.assertEqual(expression_values("2^3 + 1"), [9])
        self.assertEqual(expression_values("0,5 × 4"), [2])

    def test_no_operation_no_value(self):
        self.assertEqual(expression_values("ответ 728, проверь"), [])
        self.assertEqual(expression_values("k = 0, 1, 2, 3"), [])

    def test_safe_on_hostile_input(self):
        for s in ["9^9^9^9", "1/0", "(" * 50 + "1", "2^-3", "10^100", "__import__('os')", "1e9999"]:
            expression_values(s)  # не падает и не считает гигантские степени

    def test_leak_by_expression(self):
        self.assertTrue(expression_leak("Подставь: 2·(1 − 3⁶)/(1 − 3)", "728", ROW["task"]))
        self.assertFalse(expression_leak("Подставь: 2·(1 − 3⁵)/(1 − 3)", "728", ROW["task"]))

    def test_rounded_answer(self):
        task = "Найдите массу. Ответ округлите до сотых."
        self.assertTrue(expression_leak("m = 112,5 · 2,8 / 96", "3,28", task))  # 3.28125

    def test_integer_exact_unless_rounding_requested(self):
        self.assertFalse(expression_leak("примерно 7/2", "4", "Сколько корней?"))
        self.assertTrue(expression_leak("примерно 7/2", "4", "Ответ округлите до целых."))

    def test_answer_in_task_not_flagged(self):
        self.assertFalse(expression_leak("50 + 50", "100", "Добавили 100 мл воды."))


class Scrub(unittest.TestCase):
    def test_removes_only_leaking_sentence(self):
        text = "Ты взял лишний член. Сумма равна 2·(1 − 3⁶)/(1 − 3). Проверь показатель."
        self.assertEqual(scrub(text, "728", ROW["task"]), "Ты взял лишний член. Проверь показатель.")

    def test_semicolon_not_a_sentence_break(self):
        text = "На отрезке [−π; π] корней 5. Проверь концы отрезка."
        self.assertEqual(scrub(text, "5", "Сколько корней у sin(2x) = 0?"), "Проверь концы отрезка.")

    def test_unlocalized_leak_clears_field(self):
        self.assertEqual(scrub("ответ 728", "728", ROW["task"]), "")

    def test_guard_answer(self):
        ans = TutorAnswer("Ты взял 7 членов вместо 6. Итого 728.",
                          ["Запиши формулу суммы.", "Посчитай 2·(1 − 3⁶)/(1 − 3).", "Сравни."],
                          "Сколько членов в сумме?")
        out, touched = guard_answer(ans, ROW)
        self.assertEqual(out.diagnosis, "Ты взял 7 членов вместо 6.")
        self.assertEqual(out.hint_steps, ["Запиши формулу суммы.", "Сравни."])
        self.assertEqual(touched, 2)

    def test_correct_student_untouched(self):
        ans = TutorAnswer("Верно, 728.", ["a", "b"], "c")
        out, touched = guard_answer(ans, {**ROW, "student_answer": "728"})
        self.assertEqual((out.diagnosis, touched), ("Верно, 728.", 0))


class Hostile(unittest.TestCase):
    def test_nested_powers_are_fast(self):
        import time
        start = time.perf_counter()
        expression_values("((((((((9^12)^12)^12)^12)^12)^12)^12)^12)")
        expression_values("(10^12)^12 * (10^12)^12 * (10^12)^12 * (10^12)^12")
        self.assertLess(time.perf_counter() - start, 0.5)

    def test_huge_value_with_decimal_answer_does_not_raise(self):
        self.assertFalse(expression_leak("Подставь (10^12)^12 * (10^12)^12 * (10^12)^12.",
                                         "3,5", "Найди x."))

    def test_expression_copied_from_task_is_not_leak(self):
        self.assertFalse(expression_leak("Посчитай 15 · 4 по частям.", "60", "Вычисли 15 · 4."))
        self.assertTrue(expression_leak("Это 6 · 10.", "60", "Вычисли 15 · 4."))
        # «6·10» — не то же выражение, что «16·100» из условия
        self.assertTrue(expression_leak("Это 6 · 10.", "60", "Найди 16 · 100 − 1540."))


if __name__ == "__main__":
    unittest.main()
