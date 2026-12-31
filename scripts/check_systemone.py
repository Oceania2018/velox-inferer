#!/usr/bin/env python3
"""Is a node's System One answer the same however and whenever it is asked?

Asks seven invented questions in different ways and compares every option's probability bit for bit.
Before each pass 258 other questions push the answers out of the server's cache (256 entries), so
every pass is computed again. Standard library only. Read docs/verify-rtx-4090.md first.

    python3 scripts/check_systemone.py --url http://127.0.0.1:8010 --model qwen4-35b-a3b

Exit code 0: every pass gave the same answers. The last line is a fingerprint of them: two nodes
with the same fingerprint answer alike. SYSTEMONE_API_KEY is sent as a bearer token when set.
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request

AC = "Air conditioning - Not cooling; status Scheduled; problem: it runs but the house stays warm."
ROOF = "Roof - Leak; status Scheduled; problem: water over the garage when it rains."
QUOTE = "Air conditioning - Not cooling; status Quote rejected; problem: needs a new compressor."
SECOND = "Air conditioning - Second opinion; status Scheduled; problem: another company looks at it."
NONE = "The caller raises a maintenance problem that none of the listed orders covers"
UNCLEAR = "The talk does not show which problem it is about: greeting, small talk, another subject"

# name, orders, last turns, right answer
CASES = [
    ("new problem", {"A1": AC},
     "CALLER: My AC is still not cooling.\nAGENT: The visit is booked for tomorrow.\n"
     "CALLER: Thank you. One more thing, the toilet in the hallway is clogged.", "no_order"),
    ("back to the first", {"A2": ROOF, "A1": AC},
     "CALLER: My AC is not cooling.\nAGENT: The visit is booked for tomorrow.\n"
     "CALLER: And the roof is leaking again.\nAGENT: The roofer calls you today.\n"
     "CALLER: Okay, and the AC is tomorrow morning, right?", "A1"),
    ("second opinion", {"A1": QUOTE, "A2": SECOND},
     "CALLER: Why was the quote for the compressor rejected?\nAGENT: The owner said it was too high.\n"
     "CALLER: Okay, and when does the other company come for the second opinion?", "A2"),
    ("not maintenance", {"A2": ROOF, "A1": AC},
     "CALLER: Hi, I have a question about my rent.", "unclear"),
    ("by number", {"A2": ROOF, "A1": AC},
     "CALLER: Hi, the order number I have here is A2.", "A2"),
    ("repeat visit", {"A1": AC, "A2": ROOF},
     "AGENT: The roofer was there on Monday.\nCALLER: Yes, and it still drips over the garage.", "A2"),
    ("long call", {"A2": ROOF, "A1": AC},
     "\n".join(f"AGENT: Let me check item {i} of the list, one moment please.\nCALLER: Sure, item {i}, take your time."
               for i in range(1, 61))
     + "\nCALLER: So when does the roofer come?", "A2"),
]
WORDS = ("river stone copper window orange signal winter paper garden engine market silver bridge forest "
         "candle matrix ocean pencil rocket violet").split()


class Client:
    def __init__(self, url, model):
        self.url, self.model = url.rstrip("/"), model
        self.headers = {"Content-Type": "application/json"}
        if os.environ.get("SYSTEMONE_API_KEY"):
            self.headers["Authorization"] = "Bearer " + os.environ["SYSTEMONE_API_KEY"]

    def post(self, path, body):
        req = urllib.request.Request(self.url + path, json.dumps({"model": self.model, **body}).encode(), self.headers)
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"{path}: HTTP {e.code} {e.read()[:300]!r}") from e

    def ask(self, case, alone=False):
        _, orders, turns, _ = case
        questions = {"current": {
            "type": "choice", "instructions": "Which order is the talk about now, at its last turns?",
            "criteria": {**orders, "no_order": NONE, "unclear": UNCLEAR}}}
        if not alone:
            questions["opened"] = {
                "type": "noul", "instructions": "The agent has just opened a new order.",
                "criteria": {"true": "The agent says it is created now", "false": "It is planned, or was there before"}}
        state = ("A caller and a maintenance agent are on the phone. Decide which order the talk is about NOW. "
                 "An order named in passing is not what the talk is about.\n\nThe last turns:\n" + turns)
        a = self.post("/v1/systemone", {"state": state, "questions": questions})
        return dict(sorted(a["answers"]["current"]["probabilities"].items()))

    def flush(self, start):
        def one(i):
            g = random.Random(i)
            note = f"Note {i}. " + " ".join(g.choice(WORDS) for _ in range(12 + i % 40))
            self.post("/v1/systemone", {"state": note, "questions": {
                f"q{j}": {"type": "noul", "instructions": f"The note mentions {w}.",
                          "criteria": {"true": "It does", "false": "It does not"}}
                for j, w in enumerate(WORDS[:6])}})
        with cf.ThreadPoolExecutor(4) as ex:
            list(ex.map(one, range(start, start + 43)))

    def chat(self, stop, k):
        while not stop.is_set():
            try:
                self.post("/v1/chat/completions", {
                    "messages": [{"role": "user", "content": f"Write 300 words about a {WORDS[k % 20]} and a {WORDS[k % 7]}."}],
                    "max_tokens": 400, "temperature": 0})
            except (RuntimeError, OSError):
                time.sleep(0.2)
            k += 1


def beside_chats(c, n):
    stop = threading.Event()
    threads = [threading.Thread(target=c.chat, args=(stop, k)) for k in range(n)]
    for t in threads:
        t.start()
    time.sleep(2)
    try:
        return [c.ask(x) for x in CASES]
    finally:
        stop.set()
        for t in threads:
            t.join()


def at_once(c):
    with cf.ThreadPoolExecutor(len(CASES)) as ex:
        return list(ex.map(c.ask, CASES))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://127.0.0.1:8010")
    p.add_argument("--model", default="qwen4-35b-a3b")
    p.add_argument("--chats", type=int, default=3, help="chat requests beside the last pass (0: skip it)")
    a = p.parse_args()
    c = Client(a.url, a.model)
    try:
        version = json.loads(urllib.request.urlopen(a.url.rstrip("/") + "/version", timeout=30).read()).get("version")
    except (OSError, ValueError):
        version = "unknown"
    print("server version:", version)
    passes = [("pass 1", lambda: [c.ask(x) for x in CASES]),
              ("pass 2", lambda: [c.ask(x) for x in CASES]),
              ("pass 3", lambda: [c.ask(x) for x in CASES]),
              ("reverse order", lambda: [c.ask(x) for x in reversed(CASES)][::-1]),
              ("question alone", lambda: [c.ask(x, alone=True) for x in CASES]),
              ("alone again", lambda: [c.ask(x, alone=True) for x in CASES]),
              ("all at once", lambda: at_once(c))]
    if a.chats:
        passes.append((f"beside {a.chats} chats", lambda: beside_chats(c, a.chats)))
    first, alone, bad = None, None, 0
    for i, (name, run) in enumerate(passes):
        c.flush(43 * i)
        got = run()
        first = first or got
        if name == "question alone":  # another request than with its companion: its own reference
            alone = got
        ref = alone if "alone" in name else first
        differ = [max(abs(x[o] - y[o]) for o in y) for x, y in zip(got, ref)]
        same = sum(x == y for x, y in zip(got, ref))
        bad += len(CASES) - same
        print(f"{name:16s} same {same}/{len(CASES)}  largest difference {max(differ):.4f}", flush=True)
    print()
    for (name, _, _, right), x in zip(CASES, first):
        top = max(x, key=x.get)
        print(f"{name:18s} {'ok   ' if top == right else 'WRONG'} right {right} {x[right]:.4f}, top {top} {x[top]:.4f}")
    print("\nRESULT:", "every pass the same" if not bad else f"{bad} answers differ between passes")
    print("fingerprint:", hashlib.sha256(json.dumps(first, sort_keys=True).encode()).hexdigest()[:16])
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
