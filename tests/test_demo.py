import importlib.util
import xml.etree.ElementTree as ElementTree
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("record_demo", Path(__file__).parents[1] / "tools/record_demo.py")
record_demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(record_demo)


def test_the_demo_shows_everything_in_order_and_admits_what_was_cut():
    recording = record_demo.Recording()
    recording.type("tierserve serve <model>")
    recording.add("loading & waiting\n", after=30)
    recording.add("word " * 60)
    assert recording.skipped == pytest.approx(28)
    texts = ElementTree.fromstring(record_demo.draw(recording)).findall(".//{*}text")
    shown = "".join(text.text for text in texts)
    assert "tierserve serve <model>" in shown and "loading & waiting" in shown and shown.count("word") == 60
    assert "shortened, by 28 s" in texts[-1].text
    assert all(float(text.get("x")) + float(text.get("textLength", 0)) <= record_demo.COLUMNS * 7.83 + 40 for text in texts)
