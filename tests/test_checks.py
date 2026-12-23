import json

import pytest

from tierserve.bench.quality import grade, make_questions
from tierserve.checks import check_prediction

SETTINGS = {"context": 4096, "parallel": 1, "kv": "q8_0", "cpu_layers": [1, 2], "moe_cache_mib": 100, "moe_cache_cpu_share": 0.5}


def run(tps, status="ok", extra=(), **settings):
    config = {**SETTINGS, "model": "C:/x/m.gguf", "draft": None, "extra": list(extra), "threads": 6, **settings}
    return {"name": "r", "status": status, "config": config, "requests": [{"decode_tps": t} for t in tps]}


@pytest.fixture
def prediction():
    other = {**SETTINGS, "moe_cache_mib": 0}
    ways = [{"settings": SETTINGS, "tokens_per_second": 24.0}, {"settings": other, "tokens_per_second": 12.0}]
    return {"model": "hf:a/b/m.gguf", "best": ways[0], "all": ways}


def test_compares_only_the_same_settings(prediction):
    found = check_prediction(prediction, [run([19, 20, 30]), run([10], moe_cache_mib=0), run([99], kv="fp16")])
    assert [(c["predicted_tps"], c["measured_tps"]) for c in found] == [(24.0, 20), (12.0, 10)]
    assert found[0]["error"] == pytest.approx(0.2)
    assert [c["best"] for c in found] == [True, False]


def test_drafting_failed_and_other_models_do_not_count(prediction):
    drafting = run([50], extra=["--ple", "t", "--spec-type", "draft-mtp"])
    other = run([50], model="C:/x/other.gguf")
    assert check_prediction(prediction, [drafting, other, run([], status="failed")]) == []
    assert len(check_prediction(prediction, [run([20], extra=["--ple", "t"])])) == 1


def test_questions_are_repeatable_and_have_true_answers():
    questions = make_questions(40, seed=1)
    assert questions == make_questions(40, seed=1) and len(questions) == 40
    assert {q.kind for q in questions} == {"maths", "code"}
    assert len({q.prompt for q in questions}) == 40
    code = next(q for q in questions if q.kind == "code")
    printed = []
    exec(code.prompt.split("```python\n")[1].split("```")[0], {"print": lambda *a: printed.append(" ".join(map(str, a)))})
    assert printed == [code.answer]


@pytest.mark.parametrize(
    "reply, right",
    [("The answer is 42.", True), ("**42**", True), ("First 40, then 2 more: 1,042", False), ("42 apples cost 7", False), ("$42.00", True), ("", False)],
)
def test_grading_uses_the_last_number(reply, right):
    assert grade(reply, "42") is right
