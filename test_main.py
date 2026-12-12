import subprocess
import sys
import unittest
from pathlib import Path

from main import evaluate, select, split_sentences, terms, textrank

BASE = Path(__file__).resolve().parent


class TextRankTests(unittest.TestCase):
    def test_boundaries_of_sentences(self):
        result = split_sentences(
            "А. С. Иванов уточнил, т. е. повторил фразу. "
            "Он спросил: «Верно?» Значение равно 3.14. Конец"
        )
        self.assertEqual(result, [
            "А. С. Иванов уточнил, т. е. повторил фразу.",
            "Он спросил: «Верно?»",
            "Значение равно 3.14.",
            "Конец",
        ])

    def test_empty_text_and_case(self):
        self.assertEqual(split_sentences(" \n ... ! "), [])
        self.assertEqual(terms("ЁЛКА и ёлка"), {"елка"})
        self.assertEqual(select(["Одна фраза."], 5), [0])

    def test_middle_node_has_highest_rank(self):
        sentences = ["Схема графа.", "Графа и оценки.", "Оценки результата."]
        scores = textrank(sentences)
        self.assertAlmostEqual(sum(scores), 1)
        self.assertEqual(select(sentences, 1), [1])
        self.assertEqual(select(sentences, 3), [0, 1, 2])

    def test_isolated_nodes_remain_ordered(self):
        sentences = ["Графы.", "Таблицы.", "Числа."]
        self.assertEqual(select(sentences, 2), [0, 1])
        self.assertEqual(select(sentences, 2, "lead5"), [0, 1])

    def test_both_datasets(self):
        first = evaluate()
        second = evaluate(BASE / "expanded_examples.json")
        self.assertEqual([len(first), len(second)], [3, 3])
        for name, expected in (("textrank", 13), ("lead5", 15)):
            hits = sum(r["methods"][name]["hits"] for r in first + second)
            self.assertEqual(hits, expected)

    def test_interactive_paste_and_limit(self):
        command = [sys.executable, str(BASE / "main.py")]
        result = subprocess.run(
            command + ["--method", "lead", "--length", "1"],
            input="Первое предложение. Второе предложение.\nКОНЕЦ\n",
            text=True, capture_output=True, check=True,
        )
        self.assertEqual(result.stdout.strip(), "Первое предложение.")

    def test_empty_input_is_rejected(self):
        result = subprocess.run(
            [sys.executable, str(BASE / "main.py"), "-"],
            input="...\n", text=True, capture_output=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("в тексте нет предложений", result.stderr)


if __name__ == "__main__":
    unittest.main()
