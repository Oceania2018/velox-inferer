#!/usr/bin/env python3
"""Does a chat get the same answer when it is asked again, do forced tool calls work, and did requests
wait for kernel scratch after the start?

    python3 scripts/check_chat.py --url http://127.0.0.1:8010 --model qwen4-35b-a3b

Run it against a server that serves nothing else meanwhile: requests that run together share passes, which
rounds differently. Best on a freshly started one, which is when requests used to wait for scratch. Standard
library only, invented questions, about a minute on an RTX 5090.

Fails (exit code 1) when
- a short chat asked three times in a row gets two answers. Each run asks new questions (a random name in the
  prompt), since a server that has seen a question before cannot show the difference to the first time;
- a request with `tool_choice: "required"` gets no valid call of an offered tool, or more than 2 of the 24 get
  another call than the right one (the model itself misses one now and then);
- /metrics says the driver had to allocate kernel scratch for a request (when the server reports it).

Only reported, since it does not fail for a fault of the server alone:
- long prompts asked again. They resume from the state the first time saved, which rounds differently;
- the same tool requests without `tool_choice`: the model may answer in words.

SYSTEMONE_API_KEY is sent as a bearer token when set.
"""
import argparse
import json
import random
import re
import sys
import urllib.request

from check_systemone import WORDS, Client

CHATS = [
    "How long does it take two taps that fill a tank in 6 and 4 hours to fill it together, with a drain open that empties it in 12?",
    "Write a Python function that merges overlapping intervals.",
    "Explain in three sentences why a mixture-of-experts model can be fast.",
    "Write the opening of a letter that asks a landlord to repair a window.",
    "Compare heat pumps and gas boilers for a small house.",
    "Give five rules for naming variables, each with an example.",
    "What should a visitor see in one day in a port city?",
    "Translate into French and explain one choice: the garden gate is locked after eight.",
]
SYSTEM = ("You are the assistant of a small repair company. Answer plainly, in the language of the question. Keep to what "
          "is asked, name the numbers you used, and say so when something is not known. Never invent a price or a date.")
# Turns before the question: a prompt is cut at each turn, so chats with more of them are more easily rounded otherwise.
TURNS = [{"role": "user", "content": "Hello, I have a few questions today."},
         {"role": "assistant", "content": "Hello! Ask away, one at a time or all at once."}]
LONG = [1500, 4000, 9000]  # words
ALLOWED_MISSES = 2

ELEMENTS = ["Search field", "Search button", "Orders tab", "Invoices tab", "Save button", "Cancel button", "Notes field", "Log out link"]
STYLES = {"[6] Save": "[{0}] {1}", "6: Save": "{0}: {1}", "Save (id=6)": "{1} (id={0})"}
# task, tool, element (None: no element in it)
TASKS = [
    ("Save the changes.", "click", 5),
    ("Open the Invoices tab.", "click", 4),
    ("Open the Orders tab.", "click", 3),
    ("Cancel the edit.", "click", 6),
    ("Log out of the site.", "click", 8),
    ("Type 'gate code 12' into the Notes field.", "type_text", 7),
    ("Type 'pump' into the Search field.", "type_text", 1),
    ("Scroll down to see the rest of the page.", "scroll", None),
]


def tool(name, description, **properties):
    kinds = {k: {"type": v} for k, v in properties.items()}
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": kinds, "required": list(kinds)}}}


TOOLS = [
    tool("click", "Click an element", element="integer"),
    tool("type_text", "Type text into a field", element="integer", text="string"),
    tool("scroll", "Scroll the page", direction="string"),
    tool("finished", "The task is done", answer="string"),
]


def chat(c, content, before=(), **more):
    body = {"messages": [*before, {"role": "user", "content": content}], "temperature": 0, "max_tokens": 120,
            "chat_template_kwargs": {"enable_thinking": False}, **more}
    return c.post("/v1/chat/completions", body)["choices"][0]["message"]


def asked_again(c, prompts):
    """How many of `prompts` (text, messages before it) get one answer when asked three times in a row."""
    same = 0
    for text, before in prompts:
        same += len({chat(c, text, before).get("content") for _ in range(3)}) == 1
    return same


def call_fault(message, task):
    """What is wrong with the tool call of `message` ("" when it is the right one)."""
    _, name, element = task
    calls = message.get("tool_calls") or []
    if not calls:
        return "no call"
    f = calls[0]["function"]
    try:
        given = json.loads(f["arguments"])
    except ValueError:
        return "arguments are not JSON"
    offered = {t["function"]["name"]: t["function"]["parameters"]["required"] for t in TOOLS}
    if f["name"] not in offered or any(k not in given for k in offered[f["name"]]):
        return f"not a call of an offered tool: {json.dumps(f)}"
    if f["name"] != name or (element is not None and given.get("element") != element):
        return f"another call: {json.dumps(f)}"
    return ""


def tool_calls(c, **more):
    """The faults of every task in every style of element list, as (style, task, fault)."""
    faults = []
    for style, item in STYLES.items():
        page = "Elements: " + ", ".join(item.format(i + 1, e) for i, e in enumerate(ELEMENTS)) + ". "
        for task in TASKS:
            m = chat(c, page + "Task: " + task[0], tools=TOOLS, **more)
            faults += [(style, task[0], f) for f in [call_fault(m, task)] if f]
    return faults


def scratch_allocations(url):
    """`velox_kernel_scratch_allocations_total`, None when the server does not report it."""
    with urllib.request.urlopen(url.rstrip("/") + "/metrics", timeout=30) as r:
        m = re.search(r"^velox_kernel_scratch_allocations_total (\d+)", r.read().decode(), re.M)
    return int(m[1]) if m else None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://127.0.0.1:8010")
    p.add_argument("--model", default="qwen4-35b-a3b")
    a = p.parse_args()
    c, rng, bad = Client(a.url, a.model), random.Random(), 0

    def verdict(ok, text):
        nonlocal bad
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {text}", flush=True)

    # First, while the server may be fresh: prompts long enough to need the most scratch.
    notes = [(f"Note {rng.random()}: " + " ".join(rng.choice(WORDS) for _ in range(n)) + "\nDescribe this list in two sentences.", ()) for n in LONG]
    long_same = asked_again(c, notes)
    system = [{"role": "system", "content": SYSTEM}]
    chats = [(f"My name is {rng.choice(WORDS)} {rng.randrange(10**6)}. {q}", before)
             for q, before in zip(CHATS, [(), system, system + TURNS, TURNS] * 2)]
    same = asked_again(c, chats)
    verdict(same == len(chats), f"short chats asked three times: {same}/{len(chats)} one answer")
    total = len(STYLES) * len(TASKS)
    forced = tool_calls(c, tool_choice="required")
    misses = [f for f in forced if f[2].startswith("another call")]
    verdict(len(forced) == len(misses) <= ALLOWED_MISSES,
            f"forced tool calls: {total - len(forced) + len(misses)}/{total} valid, {total - len(forced)}/{total} right")
    for f in forced:
        print("      ", *f, sep=" | ")
    free = tool_calls(c)
    grown = scratch_allocations(a.url)
    verdict(not grown, "kernel scratch allocated on requests: " + ("not reported" if grown is None else str(grown)))
    print(f"info long prompts asked three times: {long_same}/{len(notes)} one answer")
    print(f"info tool calls without tool_choice: {total - len(free)}/{total} right, {sum(f[2] == 'no call' for f in free)} answered in words")
    print("\nRESULT:", "passed" if not bad else f"{bad} checks failed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
