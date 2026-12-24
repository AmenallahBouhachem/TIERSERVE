"""Draw charts as SVG text, straight from the results. No plotting library is needed."""

import math
from html import escape

INK, MUTED, GRID, RANGE, MEASURED, SURFACE = "#191919", "#666666", "#e4e4e4", "#d6d6d6", "#257de0", "#ffffff"
LEFT, RIGHT, TOP, ROW, WIDTH = 385, 80, 92, 38, 860
STEP = 5  # tokens/s between grid lines


def prediction_chart(rows: list[dict], tolerance=0.2) -> str:
    """One line per configuration: the range that counts as right, the prediction, and the measurement."""
    low = {row["name"]: row["predicted_tps"] / (1 + tolerance) for row in rows}
    high = {row["name"]: row["predicted_tps"] / (1 - tolerance) for row in rows}
    values = [*low.values(), *high.values(), *(row["measured_tps"] for row in rows)]
    start, end = math.floor(min(values) / STEP) * STEP, math.ceil(max(values) / STEP) * STEP
    bottom, plot = TOP + ROW * len(rows), WIDTH - LEFT - RIGHT

    def x(value):
        return round(LEFT + (value - start) / (end - start) * plot, 1)

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {bottom + 48}" width="{WIDTH}" font-family="system-ui, Segoe UI, sans-serif" font-size="13">',
        f'<rect width="{WIDTH}" height="{bottom + 48}" fill="{SURFACE}"/>',
        _text(16, 28, "Speed predicted before the download, and speed measured", size=17, weight=600),
        *_legend(tolerance),
        _text(WIDTH - 16, 58, "Error", MUTED, anchor="end"),
    ]
    for tick in range(start, end + 1, STEP):
        out.append(f'<line x1="{x(tick)}" x2="{x(tick)}" y1="{TOP - 14}" y2="{bottom}" stroke="{GRID}"/>')
        out.append(_text(x(tick), bottom + 18, str(tick), MUTED, anchor="middle"))
    out.append(_text(LEFT + plot / 2, bottom + 38, "tokens per second (higher is faster)", MUTED, anchor="middle"))
    for index, row in enumerate(sorted(rows, key=lambda row: not row["best"])):
        y, name = TOP + ROW * index + 6, row["name"]
        tag, weight = f'data-name="{escape(name)}"', 600 if row["best"] else 400
        predicted, left, right = x(row["predicted_tps"]), x(low[name]), x(high[name])
        out += [
            _text(16, y + 5, name, weight=weight),
            f'<rect {tag} x="{left}" y="{y - 6}" width="{right - left:.1f}" height="12" rx="4" fill="{RANGE}"/>',
            f'<line {tag} x1="{predicted}" x2="{predicted}" y1="{y - 10}" y2="{y + 10}" stroke="{INK}" stroke-width="2"/>',
            f'<circle {tag} cx="{x(row["measured_tps"])}" cy="{y}" r="6" fill="{MEASURED}" stroke="{SURFACE}" stroke-width="2"/>',
            _text(WIDTH - 16, y + 5, f"{row['error']:+.1%}", weight=weight, anchor="end"),
        ]
    return "\n".join([*out, "</svg>"]) + "\n"


def _legend(tolerance):
    return [
        f'<circle cx="24" cy="54" r="5" fill="{MEASURED}"/>',
        _text(36, 58, "measured", MUTED),
        f'<line x1="116" x2="116" y1="45" y2="63" stroke="{INK}" stroke-width="2"/>',
        _text(125, 58, "predicted", MUTED),
        f'<rect x="202" y="48" width="26" height="12" rx="4" fill="{RANGE}"/>',
        _text(236, 58, f"counts as right (error up to {tolerance:.0%})", MUTED),
    ]


def _text(x, y, text, color=INK, size=13, weight=400, anchor="start"):
    return f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{escape(text)}</text>'
