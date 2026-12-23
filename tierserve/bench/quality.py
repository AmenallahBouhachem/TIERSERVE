"""A small check that answers are not broken. It is not a benchmark of the model's intelligence.

The questions are generated here, so their answers are certain and nothing is copied from a public test.
"""

import random
import re
import statistics
from dataclasses import dataclass

HOW = "Think step by step briefly, then write the final number alone on the last line."


@dataclass(frozen=True)
class Question:
    kind: str
    prompt: str
    answer: str


def make_questions(n: int, seed: int = 1) -> list[Question]:
    """Half maths, half reading short Python programs."""
    rng, found = random.Random(seed), {}
    while len(found) < n:
        question = rng.choice(_MATHS if len(found) % 2 == 0 else _CODE)(rng)
        found.setdefault(question.prompt, question)
    return list(found.values())


def grade(reply: str, answer: str) -> bool:
    """Right if the last number in the reply is the answer."""
    numbers = re.findall(r"-?\d[\d,]*(?:\.\d+)?", reply)
    return bool(numbers) and float(numbers[-1].replace(",", "")) == float(answer)


def score(rows: list[dict]) -> dict:
    kinds = sorted({row["kind"] for row in rows})
    return {
        "right": sum(row["right"] for row in rows),
        "questions": len(rows),
        "by_kind": {kind: statistics.mean(row["right"] for row in rows if row["kind"] == kind) for kind in kinds},
    }


def _stock(rng):
    boxes, each, sold, new = rng.randint(4, 30), rng.randint(6, 24), rng.randint(5, 20), rng.randint(5, 60)
    text = f"A shop has {boxes} boxes with {each} pens in each. It sells {sold} pens and then receives {new} more. How many pens does it have now?"
    return _maths(text, boxes * each - sold + new)


def _journey(rng):
    v, h, w, k = rng.randint(40, 120), rng.randint(2, 6), rng.randint(40, 120), rng.randint(2, 6)
    return _maths(f"A train travels at {v} km/h for {h} hours, then at {w} km/h for {k} hours. How many kilometres does it travel in total?", v * h + w * k)


def _discount(rng):
    price, percent, coupon = 20 * rng.randint(5, 60), rng.choice([5, 10, 15, 20, 25, 30]), rng.randint(3, 40)
    text = f"A coat costs {price} euros. The price is reduced by {percent}%, and then a coupon takes off another {coupon} euros. What is the final price in euros?"
    return _maths(text, price * (100 - percent) // 100 - coupon)


def _sharing(rng):
    sweets, children = rng.randint(80, 400), rng.randint(6, 19)
    return _maths(f"{sweets} sweets are shared equally between {children} children, as many as possible each. How many sweets are left over?", sweets % children)


def _sum_loop(rng):
    n, step = rng.randint(8, 20), rng.randint(2, 4)
    return _code(f"total = 0\nfor i in range({n}):\n    if i % {step} == 0:\n        total += i\nprint(total)\n")


def _unique(rng):
    return _code(f"values = {[rng.randint(1, 6) for _ in range(rng.randint(6, 10))]}\nprint(len(set(values)))\n")


def _largest_gap(rng):
    return _code(f"values = {rng.sample(range(1, 60), 6)}\nvalues.sort()\nprint(values[-1] - values[0])\n")


def _count_pairs(rng):
    return _code(f"count = 0\nfor a in range({rng.randint(3, 6)}):\n    for b in range(a):\n        count += 1\nprint(count * {rng.randint(2, 9)})\n")


def _maths(text, answer):
    return Question("maths", f"{text} {HOW}", str(answer))


def _code(source):
    printed = []
    exec(source, {"print": printed.append})  # our own templates, never text from a model
    return Question("code", f"What does this Python program print?\n```python\n{source}```\n{HOW}", str(printed[0]))


_MATHS, _CODE = (_stock, _journey, _discount, _sharing), (_sum_loop, _unique, _largest_gap, _count_pairs)
