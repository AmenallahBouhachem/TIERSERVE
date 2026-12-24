import xml.etree.ElementTree as ET

from tierserve.bench.plots import prediction_chart

SVG = "{http://www.w3.org/2000/svg}"


def row(name, predicted, measured, best=False):
    return {"name": name, "best": best, "predicted_tps": predicted, "measured_tps": measured, "error": predicted / measured - 1}


def test_chart_places_every_run_on_one_scale():
    rows = [row("a < b & c", 20, 25), row("main one", 24, 20, best=True)]
    chart = ET.fromstring(prediction_chart(rows))
    text = [node.text for node in chart.iter(f"{SVG}text")]
    assert "a < b & c" in text and "main one" in text
    assert "-20.0%" in text and "+20.0%" in text
    dots = {dot.get("data-name"): float(dot.get("cx")) for dot in chart.iter(f"{SVG}circle") if dot.get("data-name")}
    lines = {line.get("data-name"): float(line.get("x1")) for line in chart.iter(f"{SVG}line") if line.get("data-name")}
    bars = {bar.get("data-name"): bar for bar in chart.iter(f"{SVG}rect") if bar.get("data-name")}
    per_token = (dots["a < b & c"] - dots["main one"]) / 5
    assert abs((lines["main one"] - dots["main one"]) - 4 * per_token) < 0.2
    # 20 measured against 24 predicted is exactly on the lower limit
    assert abs(float(bars["main one"].get("x")) - dots["main one"]) < 0.2


def test_chart_is_the_same_every_time():
    rows = [row("x", 10, 11, best=True)]
    assert prediction_chart(rows) == prediction_chart(rows)
