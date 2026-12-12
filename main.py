"""Составление краткого резюме русскоязычной лекции."""

import argparse
import json
import re
import sys
from itertools import combinations
from math import log1p
from pathlib import Path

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


def textrank(sentences):
    """Возвращает оценки предложений в исходном порядке."""
    count = len(sentences)
    if not count:
        return []
    tokens = [terms(sentence) for sentence in sentences]
    graph = [[] for _ in sentences]
    for i, j in combinations(range(count), 2):
        overlap = len(tokens[i] & tokens[j])
        if overlap:
            weight = overlap / (log1p(len(tokens[i])) + log1p(len(tokens[j])))
            graph[i].append((j, weight))
            graph[j].append((i, weight))

    totals = [sum(weight for _, weight in edges) for edges in graph]
    scores = [1 / count] * count
    damping = 0.85
    for _ in range(100):
        dangling = sum(score for score, total in zip(scores, totals) if not total)
        initial = (1 - damping + damping * dangling) / count
        updated = [initial] * count
        for i, edges in enumerate(graph):
            for j, weight in edges:
                updated[j] += damping * scores[i] * weight / totals[i]
        if sum(abs(a - b) for a, b in zip(updated, scores)) < 1e-8:
            return updated
        scores = updated
    return scores


def select(sentences, length, method="textrank"):
    """Выбирает индексы и упорядочивает их по позиции в лекции."""
    if method == "lead5":
        return list(range(min(length, len(sentences))))
    scores = textrank(sentences)
    ranked = sorted(range(len(sentences)), key=lambda i: (-scores[i], i))
    return sorted(ranked[:length])


def evaluate(dataset=EXAMPLES, length=5):
    examples = json.loads(dataset.read_text(encoding="utf-8-sig"))
    results = []
    for example in examples:
        sentences = split_sentences(" ".join(example["sentences"]))
        if sentences != example["sentences"]:
            title = example["title"]
            raise ValueError(f"Неожиданное разбиение в тексте «{title}»")
        reference = set(example["reference"])
        if not reference or not reference <= set(range(1, len(sentences) + 1)):
            raise ValueError(f"Некорректная разметка текста «{example['title']}»")
        methods = {}
        for name in ("textrank", "lead5"):
            ids = [i + 1 for i in select(sentences, length, name)]
            methods[name] = {
                "ids": ids,
                "hits": len(reference.intersection(ids)),
                "summary": [sentences[i - 1] for i in ids],
            }
        results.append({
            "title": example["title"],
            "sentence_count": len(sentences),
            "reference": sorted(reference),
            "methods": methods,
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
    parser.add_argument("--method", choices=("textrank", "lead"),
                        default="textrank",
                        help="TextRank или первые предложения")
    parser.add_argument("--evaluate", action="store_true",
                        help="сравнить оба метода")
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
        method = "lead5" if args.method == "lead" else "textrank"
        chosen = select(sentences, args.length, method)
        print(" ".join(sentences[i] for i in chosen))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
