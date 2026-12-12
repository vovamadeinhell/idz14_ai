"""Составление краткого резюме русскоязычной лекции."""

import argparse
import json
import re
import sys
from pathlib import Path

from neural import neural_scores

EXAMPLES = Path(__file__).with_name("examples.json")
STOP_WORDS = set("""
а без бы был была были было быть в вам вас весь во вот все всего всех вы где да
даже для до его ее ей если есть еще же за и из или им их к как когда кого кто ли
лишь можно мы на над надо наш не него нее нет ни но ну о об один она они оно
от по под при про с сам себе себя свой со так такой там те тем то тоже только
том тот тут ты у уже хотя чем что чтобы эта эти это этот я также очень более
""".split())
END = re.compile(r"""[.!?…]+[»”"')\]]*(?=\s|$)""")
ABBREVIATION = re.compile(
    r"\b(?:[Тт]\.\s*(?:[екн]\.|[дп]\b(?:\.(?=\s+[а-яё]))?)"
    r"|им\.|(?:[А-ЯЁ]\.\s*){1,2}(?=[А-ЯЁ][а-яё]))"
)
WORD = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*")


def split_sentences(text):
    """Возвращает предложения, приводя пробелы и переносы к одному пробелу."""
    clean = " ".join(text.split())
    protected = {
        i for match in ABBREVIATION.finditer(clean)
        for i in range(match.start(), match.end()) if clean[i] == "."
    }
    starts = [0]
    starts.extend(match.end() for match in END.finditer(clean)
                  if match.start() not in protected)
    starts.append(len(clean))
    parts = (clean[a:b].strip() for a, b in zip(starts, starts[1:]))
    return [part for part in parts if WORD.search(part)]


def terms(sentence):
    return set(WORD.findall(sentence.casefold().replace("ё", "е"))) - STOP_WORDS


def select(sentences, length):
    """Выбирает индексы и упорядочивает их по позиции в лекции."""
    scores = neural_scores(sentences, [terms(sentence) for sentence in sentences])
    ranked = sorted(range(len(sentences)), key=lambda i: (-scores[i], i))
    return sorted(ranked[:length])


def load_examples(dataset):
    examples = json.loads(dataset.read_text(encoding="utf-8-sig"))
    for example in examples:
        sentences = split_sentences(" ".join(example["sentences"]))
        if sentences != example["sentences"]:
            title = example["title"]
            raise ValueError(f"Неожиданное разбиение в тексте «{title}»")
        reference = set(example["reference"])
        if not reference or not reference <= set(range(1, len(sentences) + 1)):
            raise ValueError(f"Некорректная разметка текста «{example['title']}»")
    return examples


def evaluate(dataset=EXAMPLES, length=5):
    results = []
    for example in load_examples(dataset):
        sentences = example["sentences"]
        reference = set(example["reference"])
        ids = [i + 1 for i in select(sentences, length)]
        results.append({
            "title": example["title"],
            "sentence_count": len(sentences),
            "reference": sorted(reference),
            "methods": {"neural": {
                "ids": ids,
                "hits": len(reference.intersection(ids)),
                "summary": [sentences[i - 1] for i in ids],
            }},
        })
    return results


def pasted_text():
    prompt = "Вставьте текст лекции. Завершите отдельной строкой КОНЕЦ."
    print(prompt, file=sys.stderr)
    lines = []
    for line in sys.stdin:
        if line.strip() == "КОНЕЦ":
            break
        lines.append(line)
    return "".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", nargs="?",
                        help="файл UTF-8 или - для стандартного ввода")
    parser.add_argument("--length", type=int, default=5,
                        help="максимум предложений в резюме")
    parser.add_argument("--evaluate", action="store_true",
                        help="проверить нейросеть на размеченных текстах")
    parser.add_argument("--dataset", type=Path,
                        help="JSON с текстами для --evaluate")
    args = parser.parse_args()

    if args.length < 1:
        parser.error("число предложений должно быть положительным")
    if args.dataset and not args.evaluate:
        parser.error("--dataset используется вместе с --evaluate")
    if args.evaluate and args.file:
        parser.error("в режиме сравнения укажите --dataset вместо файла")

    try:
        if args.evaluate:
            result = evaluate(args.dataset or EXAMPLES, args.length)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return
        if args.file is None:
            source = pasted_text()
        elif args.file == "-":
            source = sys.stdin.read()
        else:
            source = Path(args.file).read_text(encoding="utf-8-sig")
        sentences = split_sentences(source)
        if not sentences:
            parser.error("в тексте нет предложений")
        chosen = select(sentences, args.length)
        print(" ".join(sentences[i] for i in chosen))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
