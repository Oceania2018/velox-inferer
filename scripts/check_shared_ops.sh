#!/usr/bin/env bash
# The kernels System One scoring runs on give the same bits on every card. One card can only show its
# own, so this repeats `velox selftest --suite shared-ops` as cards of other sizes would split the work
# (VELOX_SM_COUNT: RTX 5060 Ti 36, RTX 5090 Laptop 82, RTX 4090 128, RTX 5090 170, RTX PRO 6000 188).
#   scripts/check_shared_ops.sh <velox binary>      exits non-zero when a size differs or a case fails
set -uo pipefail
velox="${1:?usage: check_shared_ops.sh <velox binary>}"
bad=0
for sms in 36 82 128 170 188; do
  out=$(VELOX_SM_COUNT=$sms "$velox" selftest --suite shared-ops 2>&1) && ok=ok || ok=FAIL
  [ "$ok" = ok ] || bad=1
  echo "$ok   $sms SMs: $(grep -oE 'same bits: [0-9a-f]+' <<<"$out" | tail -1), $(tail -1 <<<"$out")"
  [ "$ok" = ok ] || grep FAIL <<<"$out"
done
exit $bad
