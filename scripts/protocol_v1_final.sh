#!/bin/bash
# Waits for the scoring chain, then runs the pre-registered analysis of R2-R4 (+ seed average) and the report.
# R1 is NOT re-analysed here: it is analysed once, by hand, as soon as its scoring is complete
# (`python3 -m accept_audit.driver analyze --root runs/protocol_v1 --runs R1`, the first unblinding).
# Idempotent apart from overwriting the R2-R4 analysis outputs and the report.
#
# As executed for the reported runs (2026-11-27, finished 23:28 UTC), with the paths made relative to the
# repository root (ROOT, LOG, REPORT and PYTHON can be set in the environment).  Added for use outside the
# original session: the check that R1 has been analysed before the seed average is formed (it had been).
set -u
cd "$(dirname "$0")/.."
ROOT=${ROOT:-runs/protocol_v1}
LOG=${LOG:-runs/logs}
REPORT=${REPORT:-runs/protocol_v1_report}
PY=${PYTHON:-python3}
mkdir -p "$LOG"
stamp() { date -u '+%Y-%m-%d %H:%M:%S UTC'; }
until grep -q "chain finished" "$LOG/protocol_v1_chain.log" 2>/dev/null; do grep -q "FAILED" "$LOG/protocol_v1_chain.log" 2>/dev/null && exit 1; sleep 30; done
[ -f "$ROOT/analysis/R1/results.json" ] || { echo "[$(stamp)] R1 has not been analysed; run analyze --runs R1 first" >> "$LOG/protocol_v1_chain.log"; exit 1; }
bash scripts/protocol_v1_post.sh
$PY -m accept_audit.driver analyze --root "$ROOT" --runs R2,R3,R4 >> "$LOG/protocol_v1_analyze_R234.log" 2>&1 \
  && echo "[$(stamp)] analyze R2-R4 + seed average ok" >> "$LOG/protocol_v1_chain.log" || { echo "[$(stamp)] analyze R2-R4 FAILED" >> "$LOG/protocol_v1_chain.log"; exit 1; }
$PY -m accept_audit.driver report --root "$ROOT" --out "$REPORT" >> "$LOG/protocol_v1_report.log" 2>&1 \
  && echo "[$(stamp)] final report ok" >> "$LOG/protocol_v1_chain.log" || echo "[$(stamp)] report FAILED" >> "$LOG/protocol_v1_chain.log"
