"""Тесты страховки формата: python3 -m unittest discover -s tests"""

import csv
import json
import os
import unittest
from pathlib import Path

os.environ.setdefault("TUTOR_BACKEND", "rule")

from app import tutor as T  # noqa: E402
from app.leak import leaks_answer  # noqa: E402
from bench.run_bench import looks_kazakh  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ROW = {"language": "ru", "subject": "math", "task": "Найдите 2+3.",
       "correct_answer": "5", "student_answer": "6"}


class FakeBackend:
    def __init__(self, out):
        self.out, self.last = out, {"finish_reason": "stop"}

    def generate(self, row, fewshot):
        if isinstance(self.out, Exception):
            raise self.out
        return self.out


def tutor_with(out):
    t = T.Tutor(backend="rule", fewshot_k=0)
    t.backend = FakeBackend(out)
    return t


class CompleteAnswer(unittest.TestCase):
    def test_fallback_language_and_shape(self):
        for lang in ("ru", "kk"):
            for student in ("5", "6"):
                row = {**ROW, "language": lang, "student_answer": student}
                ans, src = T.complete_answer(None, row)
                self.assertEqual(src, "fallback")
                self.assertTrue(ans.diagnosis and ans.check_question)
                self.assertTrue(2 <= len(ans.hint_steps) <= 4)
                self.assertEqual(looks_kazakh(ans.text()), lang == "kk")

    def test_patch_missing_parts(self):
        ans, src = T.complete_answer(T.TutorAnswer("", ["Шаг 1"], ""), ROW)
        self.assertEqual(src, "patched")
        self.assertEqual(ans.hint_steps[0], "Шаг 1")
        self.assertEqual(len(ans.hint_steps), 2)
        self.assertTrue(ans.diagnosis and ans.check_question)

    def test_too_many_hints_trimmed(self):
        ans, src = T.complete_answer(T.TutorAnswer("д", list("abcdef"), "в"), ROW)
        self.assertEqual((len(ans.hint_steps), src), (4, "patched"))

    def test_untouched_when_complete(self):
        ans, src = T.complete_answer(T.TutorAnswer("д", ["a", "b"], "в"), ROW)
        self.assertEqual(src, "model")

    def test_fallback_never_leaks_on_train(self):
        with (ROOT / "data/train.csv").open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                ans, _ = T.complete_answer(None, row)
                self.assertFalse(leaks_answer(ans.text(), row["correct_answer"], row["task"]),
                                 row["id"])


class TutorAnswerPath(unittest.TestCase):
    def test_exception_gives_fallback(self):
        t = tutor_with(TimeoutError("slow"))
        ans, raw = t.answer(ROW)
        self.assertEqual(t.last["source"], "fallback")
        self.assertTrue(raw.startswith("ERROR"))
        self.assertTrue(ans.diagnosis)

    def test_source_none_without_fallback(self):
        os.environ["TUTOR_FALLBACK"] = "0"
        try:
            t = tutor_with("not json")
            t.answer(ROW)
            self.assertEqual(t.last["source"], "none")
        finally:
            os.environ.pop("TUTOR_FALLBACK")

    def test_truncated_json_gives_fallback(self):
        t = tutor_with('{"diagnosis": "Ошибка в знаке", "hint_steps": ["Проверь')
        ans, _ = t.answer(ROW)
        self.assertEqual(t.last["source"], "fallback")

    def test_valid_json_is_model(self):
        out = json.dumps({"diagnosis": "Ты сложил неверно.", "hint_steps": ["Сложи единицы.",
                          "Проверь перенос."], "check_question": "Чему равно 2+2?"},
                         ensure_ascii=False)
        t = tutor_with(out)
        ans, _ = t.answer(ROW)
        self.assertEqual(t.last["source"], "model")
        self.assertEqual(ans.diagnosis, "Ты сложил неверно.")

    def test_leaky_diagnosis_is_replaced_not_blank(self):
        out = json.dumps({"diagnosis": "Правильный ответ 5.", "hint_steps": ["Сложи.",
                          "Проверь."], "check_question": "Сколько будет?"}, ensure_ascii=False)
        t = tutor_with(out)
        ans, _ = t.answer(ROW)
        self.assertEqual(t.last["source"], "patched")
        self.assertNotIn("5", ans.text())

    def test_fallback_can_be_disabled(self):
        os.environ["TUTOR_FALLBACK"] = "0"
        try:
            ans, _ = tutor_with("not json").answer(ROW)
            self.assertIsNone(ans)
        finally:
            os.environ.pop("TUTOR_FALLBACK")


class LanguageGuard(unittest.TestCase):
    RU_OUT = json.dumps({"diagnosis": "Ты перепутал формулу.", "hint_steps": ["Запиши формулу.",
                         "Подставь числа."], "check_question": "Какая формула верна?"},
                        ensure_ascii=False)

    def test_off_by_default_keeps_model_answer(self):
        t = tutor_with(self.RU_OUT)
        t.answer({**ROW, "language": "kk"})
        self.assertEqual(t.last["source"], "model")

    def test_on_replaces_wrong_language(self):
        os.environ["TUTOR_LANG_GUARD"] = "1"
        try:
            t = tutor_with(self.RU_OUT)
            ans, _ = t.answer({**ROW, "language": "kk"})
            self.assertEqual(t.last["source"], "fallback_lang")
            self.assertTrue(looks_kazakh(ans.text()))
            t = tutor_with(self.RU_OUT)
            t.answer(ROW)  # ru-запись, ru-ответ — не трогаем
            self.assertEqual(t.last["source"], "model")
        finally:
            os.environ.pop("TUTOR_LANG_GUARD")


class Dedupe(unittest.TestCase):
    def test_repeated_hints_removed_and_padded(self):
        row = {"language": "ru", "student_answer": "7", "correct_answer": "3"}
        h = "Перенеси слагаемое в другую часть уравнения."
        ans, src = T.complete_answer(T.TutorAnswer("Ошибка в знаке.", [h, h + " ", h.upper()],
                                                   "Почему?"), row)
        self.assertEqual(src, "patched")
        self.assertEqual(len(ans.hint_steps), 2)
        self.assertEqual(ans.hint_steps[0], h)
        self.assertNotEqual(T._norm_hint(ans.hint_steps[1]), T._norm_hint(h))

    def test_distinct_hints_kept(self):
        hints = ["Запиши закон Ома для участка цепи.", "Подставь сопротивление и найди ток."]
        self.assertEqual(T.dedupe_hints(hints), hints)


class ForeignScript(unittest.TestCase):
    def test_cjk_is_wrong_language(self):
        self.assertTrue(T.wrong_language("Используй формулу для изменения浓度.", "ru"))
        self.assertFalse(T.wrong_language("Используй формулу C₁V₁ = C₂V₂.", "ru"))


class RuleUnchanged(unittest.TestCase):
    def test_rule_backend_not_patched(self):
        t = T.Tutor(backend="rule", fewshot_k=0)
        ans, _ = t.answer({**ROW, "student_answer": "5"})
        self.assertEqual(len(ans.hint_steps), 1)  # как в шаблоне организаторов


class Schema(unittest.TestCase):
    def test_unknown_mode_rejected(self):
        with self.assertRaises(ValueError):
            T.answer_schema("bounde")

    def test_modes(self):
        self.assertIsNone(T.answer_schema("none"))
        s = T.answer_schema("schema")
        self.assertEqual(list(s["properties"]), ["diagnosis", "hint_steps", "check_question"])
        self.assertEqual(s["required"], list(s["properties"]))
        self.assertNotIn("maxLength", s["properties"]["diagnosis"])
        b = T.answer_schema("bounded")
        self.assertIn("maxLength", b["properties"]["diagnosis"])
        self.assertEqual(b["properties"]["hint_steps"]["minItems"], 2)
        self.assertFalse(b["additionalProperties"])


if __name__ == "__main__":
    unittest.main()
