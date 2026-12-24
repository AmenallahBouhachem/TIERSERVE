"""Record `tierserve serve`, which shows its plan first, and a question as an animated SVG for the README.

python tools/record_demo.py MODEL.gguf --ngram TABLE.gguf --out docs/demo.svg

The text and its timing are real. Only waiting longer than two seconds is shortened, and the picture says so.
"""

import argparse
import os
import re
import signal
import subprocess
import sys
import textwrap
import time
from html import escape
from pathlib import Path

COLUMNS, LONGEST_WAIT, PAUSE_AT_END = 108, 2.0, 6.0
QUESTION = "Explain in three sentences why a mixture-of-experts model can run on a small GPU."


class Recording:
    """Pieces of text and the moment each one appeared."""

    def __init__(self):
        self.pieces, self.now, self.skipped = [], 0.0, 0.0

    def add(self, text, after=0.0, kind="out"):
        wait = min(after, LONGEST_WAIT)
        self.skipped += after - wait
        self.now += wait
        self.pieces.append((self.now, text, kind))

    def type(self, command):
        self.add("$ ", 0.8, "prompt")
        for word in re.findall(r"\S+\s*", command):
            self.add(word, 0.12, "command")
        self.add("\n", 0.3)

    def output_of(self, process, until=None):
        """Follow a program's output, to its end or to a line that contains `until`."""
        last, line = time.perf_counter(), ""
        while piece := os.read(process.stdout.fileno(), 4096).decode("utf-8", "replace").replace("\r", ""):
            now = time.perf_counter()
            self.add(piece, now - last)
            last, line = now, (line + piece)[-2000:]
            if until and until in line and line.endswith("\n"):
                return
        if until:
            raise SystemExit(f"stopped before {until!r}:\n{line}")


def record(args) -> Recording:
    tierserve, python = [sys.executable, "-u", "-m", "tierserve.cli"], [sys.executable, "-u"]
    options = [args.model, "--spare-ram", str(args.spare_ram)]
    table = ["--ngram", args.ngram] if args.ngram else []
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    group = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if sys.platform == "win32" else {"start_new_session": True}

    def start(command, **more):
        return subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, **more)

    recording, name = Recording(), Path(args.model).name
    recording.type(f"tierserve serve {name}" + (f" --ngram {Path(args.ngram).name}" if args.ngram else ""))
    server = start([*tierserve, "serve", *options, *table], **group)
    try:
        recording.output_of(server, until="Ctrl+C stops it")
        recording.add("\n", 0.5)
        recording.type(f'python examples/ask.py "{QUESTION}"')
        recording.output_of(start([*python, "examples/ask.py", QUESTION]))
    finally:
        server.send_signal(signal.CTRL_BREAK_EVENT if sys.platform == "win32" else signal.SIGINT)
        server.wait(60)
    return recording


def draw(recording) -> str:
    """Every piece is there from the start, and becomes visible at its moment."""
    lines, column = [[]], 0
    for moment, text, kind in recording.pieces:
        for part in re.findall(r"\n|\S+ *| +", text):
            if part == "\n":
                lines.append([])
                column = 0
                continue
            for chunk in textwrap.wrap(part, COLUMNS, drop_whitespace=False):
                if column + len(chunk.rstrip()) > COLUMNS:
                    lines.append([])
                    column = 0
                lines[-1].append((moment, column, chunk, kind))
                column += len(chunk)
    while lines and not lines[-1]:
        lines.pop()
    note = "Real output and timing" + (f"; waits longer than {LONGEST_WAIT:g} s are shortened, by {recording.skipped:.0f} s in total." if recording.skipped >= 1 else ".")
    width, height, total = COLUMNS * 7.83 + 40, len(lines) * 20 + 84, recording.now + PAUSE_AT_END
    moments = {moment: i for i, moment in enumerate(sorted({moment for moment, *_ in recording.pieces}))}
    style = "".join(
        f"@keyframes k{i}{{0%,{100 * moment / total:.3f}%{{opacity:0}}{100 * moment / total + 0.001:.3f}%,100%{{opacity:1}}}}.k{i}{{animation:k{i} {total:.2f}s step-end infinite}}"
        for moment, i in moments.items()
    )
    body = "".join(
        f'<text x="{20 + column * 7.83:.1f}" y="{54 + row * 20}" textLength="{len(text) * 7.83:.1f}" class="k{moments[moment]} {kind}" xml:space="preserve">{escape(text)}</text>'
        for row, line in enumerate(lines)
        for moment, column, text, kind in line
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width:.0f} {height}" width="{width:.0f}" role="img" aria-label="TierServe chooses settings, starts the engine and answers a question">'
        f"<style>text{{font:13px Consolas,Menlo,'DejaVu Sans Mono',monospace;fill:#d6d9de}}.prompt{{fill:#7a828e}}.command{{fill:#fff;font-weight:bold}}.note{{fill:#7a828e}}{style}"
        f"@media (prefers-reduced-motion:reduce){{text{{animation:none!important}}}}</style>"
        f'<rect width="100%" height="100%" rx="8" fill="#15181d"/><circle cx="22" cy="20" r="5" fill="#4a515c"/><circle cx="40" cy="20" r="5" fill="#4a515c"/><circle cx="58" cy="20" r="5" fill="#4a515c"/>'
        f'{body}<text x="20" y="{height - 14}" class="note">{escape(note)}</text></svg>\n'
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model")
    parser.add_argument("--ngram")
    parser.add_argument("--spare-ram", type=float, default=1.5)
    parser.add_argument("--out", default="docs/demo.svg")
    args = parser.parse_args()
    recording = record(args)
    Path(args.out).write_text(draw(recording), encoding="utf-8", newline="\n")
    print(f"saved {args.out}: {recording.now:.0f} s, {recording.skipped:.0f} s of waiting cut")


if __name__ == "__main__":
    main()
