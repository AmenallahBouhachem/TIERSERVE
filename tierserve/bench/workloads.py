"""Prompts for benchmarks: the same for every engine, and different for every repetition."""

import random

TASKS = {
    "chat": "Summarise the notes above for a friend, in plain language.",
    "code": "Write a Python function that parses the records above into a list of dictionaries, then explain it.",
    "maths": "Work out the total of all the amounts in the list above, step by step.",
}
SANITY_PROMPT, SANITY_ANSWER = "What is 17 + 25? Reply with the number only.", "42"

_PEOPLE = "Amal Bruno Chen Dalia Emeka Farid Greta Hana Ivo Jun Kofi Lena".split()
_PLACES = "library harbour station market garden museum bakery school".split()
_ACTIONS = "visited repaired painted measured photographed closed opened described".split()


def make_prompt(kind: str, tokens: int, seed: int) -> str:
    """About `tokens` tokens long. The seed comes first, so a prompt cache cannot reuse an earlier prompt."""
    if kind not in TASKS:
        raise ValueError(f"unknown workload {kind!r}, use one of {tuple(TASKS)}")
    rng = random.Random(f"{kind}-{seed}")
    lines, words = [f"Document {rng.randrange(10**9)}, version {seed}."], 4
    while words < tokens * _WORDS_PER_TOKEN[kind]:
        lines.append(_LINES[kind](rng))
        words += len(lines[-1].split())
    return "\n".join(lines) + "\n\n" + TASKS[kind]


def _chat(rng):
    return (
        f"{rng.choice(_PEOPLE)} {rng.choice(_ACTIONS)} the {rng.choice(_PLACES)} on day {rng.randint(1, 365)} "
        f"and told {rng.choice(_PEOPLE)} that it had changed since the last visit."
    )


def _code(rng):
    return f"id={rng.randint(1000, 9999)}; owner={rng.choice(_PEOPLE)}; place={rng.choice(_PLACES)}; size={rng.randint(1, 500)}"


def _maths(rng):
    return f"- {rng.choice(_PLACES)}: {rng.randint(10, 9999)} plus {rng.randint(10, 999)} for {rng.choice(_PEOPLE)}"


_LINES = {"chat": _chat, "code": _code, "maths": _maths}
# Rough lengths; the real token count of every request is recorded by the runner.
_WORDS_PER_TOKEN = {"chat": 0.8, "code": 0.2, "maths": 0.5}
