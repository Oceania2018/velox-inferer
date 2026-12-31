# To verify on an RTX 4090: System One answers must repeat, and equal every other card's

Status: **passed on two nodes with 0.3.6** (result at the end), without the restarts of steps 4 and 5. Run it on
every RTX 4090 node after an update and record the result. The first part is that answers repeat, the second that
they equal the other cards' bit for bit: since 0.3.6 scoring runs on kernels every card shares.

## The problem

Two RTX 4090 nodes on the `rtx-4090` branch, asked the same five `choice` questions of `POST /v1/systemone`
(Qwen4-35B-A3B), gave different probabilities for the same option:

| Question | Node 1 | Node 2 |
|---|---:|---:|
| new problem, no order covers it | 0.451 | 0.316 |
| talk returns to the first order | 0.964 | 0.919 |
| second opinion by another company | 0.658 | 0.235 |
| not a maintenance question | 0.125 | 0.145 |
| caller reads out an order number | 0.978 | 0.959 |

Every question has one clear answer, and the third one changes sides. Their versions and settings were not
compared.

What is known from the other cards:

- 0.3.4 had a bug that let a prompt read other experts' weights once the expert pool gave slots back
  (CHANGES.md, "prefill read the wrong experts"). It needs `Backend::moe_bank_whole`, which the `rtx-4090`
  kernels do not implement, so it should **not** be the cause here.
- An answer is one next-token distribution. It moves with any change of rounding: KV format, activation
  format, or another kernel for another prompt width.
- Until 0.3.5 a question resumed from the few prompt tokens it shares with the lane's previous request. When that
  request was short, those tokens had been computed by other kernels, and the answer moved: on an RTX 5090 one option
  went from 0.99 to 0.04 by asking in another order. 0.3.5 feeds every question from the start. This is the **likely
  cause** here (the two nodes had served different requests), but it was not confirmed on this card.
- The card itself matters little if at all: one branch on two different cards gave equal numbers for two of the
  three questions compared (the third, 0.022 against 0.048, may be a difference in settings). Two nodes with one
  build and one configuration should therefore agree.

## Reproduce

`scripts/check_systemone.py` needs Python 3 and nothing else. Its questions are invented. It asks them in eight
ways (three passes, reverse order, each alone twice, all at once, beside three chats) and clears the server's answer
cache before each, because an exact repeat is otherwise answered from it.

1. Update and rebuild, then check the version. It must be 0.3.6 or later:

   ```sh
   curl -s http://127.0.0.1:8010/version
   ```

2. Check the shared kernels alone, with the server stopped or 2 GiB of device memory free (seconds, no model):

   ```sh
   velox selftest --suite shared-ops
   ```

   The last case, `every card gives the same bits`, is the comparison with the other cards.
3. With no other traffic on the node:

   ```sh
   python3 scripts/check_systemone.py --url http://127.0.0.1:8010 --model qwen4-35b-a3b | tee check-1.txt
   ```

4. Restart the server and run it again (`check-2.txt`).
5. Restart it with a fixed, smaller `--expert-slots` (half of the number in the `expert slots` log line) and
   run it again (`check-3.txt`). Then restore the setting.
6. Do steps 1 to 5 on the second RTX 4090 node.

## Pass

- `shared-ops` has no failed case.
- Every run ends with `RESULT: every pass the same` and reports the answers equal to
  `scripts/systemone_reference.json` (exit code 0).

The `ok` / `WRONG` column says whether the right answer came first. It is information, not part of the pass.

## If it fails

| What differs | Look at |
|---|---|
| a `shared-ops` case | that kernel: compare its machine code for sm_89 and sm_120 |
| steady, but not the reference | `shared-ops` first; then `VELOX_SCORE_KERNELS` (must be unset), `--kv-format` |
| only `beside 3 chats` or `all at once` | prompts fed next to decoding lanes, or several prompts in one pass |
| only `reverse order` or `alone again` | state left by another request (`VELOX_SCORE_REUSE` must be unset) |
| runs before and after a restart | expert placement, uninitialised memory |
| only the run with fewer slots | experts read from system RAM |
| the two nodes, each steady | commit, server arguments, `VELOX_*` variables, driver version; make them equal and run again |

Useful to compare on both nodes: `GET /version`, the server's arguments, `env | grep VELOX_`, `nvidia-smi`.
`VELOX_MOE_ATOMIC` and `--kv-format` change the arithmetic, so they must be equal.

## Result

| Date | Node | Commit | Run 1 / 2 / 3 | Fingerprint | Notes |
|---|---|---|---|---|---|
| 2026-12-31 | 1 and 2 | `5fc290f` (0.3.6) | passed / not run / not run | `b905399e6ed39641` | equal to the reference; 98 of 98 further answers equal an RTX 5090's; 4,500 expert slots, `--prefill-chunk 4096`; `shared-ops` not run on the nodes |
