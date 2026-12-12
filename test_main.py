import subprocess
import sys
import unittest
from pathlib import Path

from main import evaluate, load_examples, select, split_sentences, terms
from neural import features, load_model
from train_neural import TRAINING, train, training_rows

BASE = Path(__file__).resolve().parent


class TextInputTests(unittest.TestCase):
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

    def test_interactive_paste_and_limit(self):
        command = [sys.executable, str(BASE / "main.py")]
        result = subprocess.run(
            command + ["--length", "1"],
            input="Первое предложение. Второе предложение.\nКОНЕЦ\n",
            text=True, capture_output=True, check=True,
        )
        self.assertIn(result.stdout.strip(), ["Первое предложение.", "Второе предложение."])

    def test_empty_input_is_rejected(self):
        result = subprocess.run(
            [sys.executable, str(BASE / "main.py"), "-"],
            input="...\n", text=True, capture_output=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("в тексте нет предложений", result.stderr)


class NeuralTests(unittest.TestCase):
    def test_features_use_document_context(self):
        sentences = ["Например, граф.", "Граф представляет данные."]
        rows = features(sentences, [terms(sentence) for sentence in sentences])
        self.assertEqual([len(row) for row in rows], [8, 8])
        self.assertEqual([row[0] for row in rows], [0, 1])
        self.assertGreater(rows[0][2], 0)
        self.assertEqual(rows[0][6], 1)
        self.assertEqual(rows[1][4], 1)

    def test_training_reproduces_shipped_weights(self):
        fitted = train(training_rows(load_examples(TRAINING)))
        shipped = load_model()
        for expected, actual in zip(shipped.hidden_weights, fitted.hidden_weights):
            for a, b in zip(expected, actual):
                self.assertAlmostEqual(a, b, places=10)
        for a, b in zip(shipped.hidden_bias, fitted.hidden_bias):
            self.assertAlmostEqual(a, b, places=10)
        for a, b in zip(shipped.output_weights, fitted.output_weights):
            self.assertAlmostEqual(a, b, places=10)
        self.assertAlmostEqual(shipped.output_bias, fitted.output_bias, places=10)

    def test_neural_scores_on_held_out_examples(self):
        rows = evaluate() + evaluate(BASE / "expanded_examples.json")
        self.assertEqual(len(rows), 6)
        self.assertTrue(all(set(row["methods"]) == {"neural"} for row in rows))
        selected = [row["methods"]["neural"] for row in rows]
        self.assertEqual(sum(r["hits"] for r in selected), 19)
        for result in selected:
            self.assertEqual(result["ids"], sorted(set(result["ids"])))
            self.assertEqual(len(result["ids"]), 5)

    def test_neural_is_default_in_cli(self):
        result = subprocess.run(
            [sys.executable, str(BASE / "main.py"), str(BASE / "demo_lecture.txt")],
            text=True, capture_output=True, check=True,
        )
        expected = evaluate()[0]["methods"]["neural"]["summary"]
        self.assertEqual(result.stdout.strip(), " ".join(expected))


if __name__ == "__main__":
    unittest.main()
