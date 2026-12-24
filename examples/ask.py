"""Ask a running `tierserve serve` a question with OpenAI's own library.

uv run --with openai examples/ask.py "Why is the sky blue?"
"""

import sys

from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="not needed")
answer = client.chat.completions.create(
    model=client.models.list().data[0].id,
    messages=[{"role": "user", "content": sys.argv[1]}],
    max_tokens=300,
    stream=True,
    extra_body={"reasoning_effort": "none"},  # answer at once, without thinking first
)
timings = {}
for event in answer:
    timings = getattr(event, "timings", None) or timings  # the engine's own figures
    if event.choices and event.choices[0].delta.content:
        print(event.choices[0].delta.content, end="", flush=True)
print(f"\n\n{timings['predicted_n']} tokens at {timings['predicted_per_second']:.1f} tokens/s")
