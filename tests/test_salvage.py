import unittest

from app.salvage import salvage_json


class Salvage(unittest.TestCase):
    def test_complete_json_unchanged(self):
        s = '{"diagnosis": "Ошибка в знаке.", "hint_steps": ["a b c", "d e f"], "check_question": "Why?"}'
        self.assertEqual(salvage_json(s)["check_question"], "Why?")

    def test_cut_inside_hint_keeps_last_sentence(self):
        s = ('{"diagnosis": "Ученик перепутал знак при переносе слагаемого.", '
             '"hint_steps": ["Перенеси слагаемое в другую часть. Смени его зна')
        d = salvage_json(s)
        self.assertEqual(d["hint_steps"], ["Перенеси слагаемое в другую часть."])

    def test_cut_inside_diagnosis_word_boundary(self):
        d = salvage_json('{"diagnosis": "Ученик перепутал знак при переносе слагаемого через ра')
        self.assertEqual(d, {"diagnosis": "Ученик перепутал знак при переносе слагаемого через"})

    def test_short_fragment_dropped(self):
        self.assertIsNone(salvage_json('{"diagnosis": "Ученик перепутал зна'))

    def test_unfinished_hint_dropped(self):
        d = salvage_json('{"diagnosis": "Ошибка в знаке.", "hint_steps": ["Шаг один.", "Жалпы масса = концентрация')
        self.assertEqual(d["hint_steps"], ["Шаг один."])
        d = salvage_json('{"diagnosis": "Ошибка в знаке.", "hint_steps": ["Жалпы масса')
        self.assertEqual(d["hint_steps"], [])

    def test_cut_after_key(self):
        d = salvage_json('{"diagnosis": "Ошибка в знаке.", "hint_steps": ["Шаг один."], "check_')
        self.assertEqual(d, {"diagnosis": "Ошибка в знаке.", "hint_steps": ["Шаг один."]})

    def test_cut_after_colon(self):
        d = salvage_json('{"diagnosis": "Ошибка в знаке.", "hint_steps":')
        self.assertEqual(d, {"diagnosis": "Ошибка в знаке."})

    def test_escape_at_end(self):
        self.assertIsNone(salvage_json('{"diagnosis": "Формула \\'))
        d = salvage_json('{"diagnosis": "Используется формула площади круга через радиус \\')
        self.assertEqual(d, {"diagnosis": "Используется формула площади круга через радиус"})

    def test_garbage(self):
        self.assertIsNone(salvage_json("ERROR"))
        self.assertIsNone(salvage_json(""))
        self.assertIsNone(salvage_json('{"'))


if __name__ == "__main__":
    unittest.main()
