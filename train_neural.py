"""Обучение нейросети на размеченных учебных фрагментах."""

import json
from pathlib import Path
from random import Random
from tempfile import NamedTemporaryFile

from main import load_examples, terms
from neural import FEATURE_NAMES, MODEL, SentenceNetwork, features

TRAINING = Path(__file__).with_name("neural_training.json")
HIDDEN_SIZE = 6
EPOCHS = 300
RATE = 0.045
SEED = 14


def training_rows(examples):
    rows = []
    for example in examples:
        sentences = example["sentences"]
        inputs = features(sentences, [terms(sentence) for sentence in sentences])
        rows.extend((row, i in example["reference"])
                    for i, row in enumerate(inputs, 1))
    return rows


def train(rows):
    rng = Random(SEED)
    order = list(rows)
    network = SentenceNetwork(
        [[rng.uniform(-0.4, 0.4) for _ in FEATURE_NAMES] for _ in range(HIDDEN_SIZE)],
        [0.0] * HIDDEN_SIZE,
        [rng.uniform(-0.4, 0.4) for _ in range(HIDDEN_SIZE)],
        0.0,
    )
    for _ in range(EPOCHS):
        rng.shuffle(order)
        for row, target in order:
            hidden, probability = network.forward(row)
            error = probability - target
            for i, activation in enumerate(hidden):
                delta = error * network.output_weights[i] * (1 - activation ** 2)
                network.output_weights[i] -= RATE * error * activation
                network.hidden_bias[i] -= RATE * delta
                for j, value in enumerate(row):
                    network.hidden_weights[i][j] -= RATE * delta * value
            network.output_bias -= RATE * error
    return network


def main():
    examples = load_examples(TRAINING)
    rows = training_rows(examples)
    network = train(rows)
    data = {"features": FEATURE_NAMES, "parameters": vars(network)}
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=MODEL.parent,
                            delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(data, handle, indent=2)
            handle.write("\n")
            handle.close()
            temporary.replace(MODEL)
        finally:
            temporary.unlink(missing_ok=True)
    print(f"Обучение завершено. Фрагментов: {len(examples)}, предложений: {len(rows)}.")
    print(f"Веса сохранены в {MODEL.name}.")


if __name__ == "__main__":
    main()
