"""Нейросетевая оценка предложений для экстрактивного реферирования."""

import json
from collections import Counter
from math import exp, tanh
from pathlib import Path

MODEL = Path(__file__).with_name("neural_weights.json")
FEATURE_NAMES = (
    "position", "length", "repeated_share", "term_frequency",
    "definition", "method", "example", "conclusion",
)
MARKERS = (
    ("называет", "определя", "понимают", "это", "представляет"),
    ("использу", "позволя", "применя", "вычисля", "основан", "нужно"),
    ("например", "предположим", "рассмотрим", "допустим", "примере"),
    ("итог", "следовательно", "важно", "поэтому", "таким образом"),
)


def features(sentences, word_sets):
    """Строит числовое описание каждого предложения с учётом всей лекции."""
    counts = Counter(word for words in word_sets for word in words)
    scale = max(1, len(sentences) - 1)
    rows = []
    for i, (sentence, words) in enumerate(zip(sentences, word_sets)):
        others = [counts[word] - 1 for word in words]
        size = max(1, len(words))
        normalized = sentence.casefold().replace("ё", "е")
        indicators = [float(any(marker in normalized for marker in group))
                      for group in MARKERS]
        rows.append([
            i / scale,
            min(len(words) / 18, 1),
            sum(value > 0 for value in others) / size,
            sum(others) / (size * scale),
            *indicators,
        ])
    return rows


class SentenceNetwork:
    def __init__(self, hidden_weights, hidden_bias, output_weights, output_bias):
        self.hidden_weights = hidden_weights
        self.hidden_bias = hidden_bias
        self.output_weights = output_weights
        self.output_bias = output_bias

    def forward(self, row):
        hidden = [tanh(bias + sum(weight * x for weight, x in zip(weights, row)))
                  for bias, weights in zip(self.hidden_bias, self.hidden_weights)]
        logit = self.output_bias + sum(weight * value for weight, value in
                                       zip(self.output_weights, hidden))
        probability = 1 / (1 + exp(-max(-60, min(60, logit))))
        return hidden, probability


def load_model(path=MODEL):
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["features"] != list(FEATURE_NAMES):
        raise ValueError("Веса нейросети не соответствуют признакам программы")
    return SentenceNetwork(**data["parameters"])


def neural_scores(sentences, word_sets):
    network = load_model()
    return [network.forward(row)[1] for row in features(sentences, word_sets)]
