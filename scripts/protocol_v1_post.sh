#!/bin/bash
# Label-free stages of PROTOCOL v1.0 + Amendment 2 that are not in protocol_v1_chain.sh.
# No outcome metric is computed here.  Idempotent: finished outputs are skipped; run it again at any time.
#
# As executed for the reported runs, with the paths made relative to the repository root
# (ROOT, LOG and PYTHON can be set in the environment).
set -u
cd "$(dirname "$0")/.."
ROOT=${ROOT:-runs/protocol_v1}
LOG=${LOG:-runs/logs}
PY=${PYTHON:-python3}
mkdir -p "$LOG"
stamp() { date -u '+%Y-%m-%d %H:%M:%S UTC'; }
if [ -f "$ROOT/R1/anchors.csv" ]; then
  $PY -m accept_audit.driver extras --root "$ROOT" --runs R1 >> "$LOG/protocol_v1_extras_R1.log" 2>&1 \
    && echo "[$(stamp)] extras R1 ok" >> "$LOG/protocol_v1_chain.log" || echo "[$(stamp)] extras R1 FAILED" >> "$LOG/protocol_v1_chain.log"
fi
for r in R2 R3 R4; do
  if [ -f "$ROOT/$r/anchors.csv" ]; then
    $PY -m accept_audit.driver cheap --root "$ROOT" --runs $r >> "$LOG/protocol_v1_cheap_R234.log" 2>&1 \
      && echo "[$(stamp)] cheap $r ok" >> "$LOG/protocol_v1_chain.log" || echo "[$(stamp)] cheap $r FAILED" >> "$LOG/protocol_v1_chain.log"
  fi
done
$PY -m accept_audit.driver provenance --root "$ROOT" >> "$LOG/protocol_v1_provenance.log" 2>&1 \
  && echo "[$(stamp)] provenance ok" >> "$LOG/protocol_v1_chain.log" || echo "[$(stamp)] provenance FAILED" >> "$LOG/protocol_v1_chain.log"
