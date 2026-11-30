#!/bin/bash
# Scoring chain for PROTOCOL v1.0 on the real data (no outcome metric is computed by any of these stages).
# Resumable: every stage skips finished units; re-run this script after an interruption.
#
# This is the script that produced the reported runs (executed 2026-11-27 12:33 UTC in the background), with the
# paths made relative to the repository root.  ROOT, LOG and PYTHON can be set in the environment.
# It does not run `prepare` (run it first), `cheap` for R1, `extras`, `provenance` (scripts/protocol_v1_post.sh),
# `analyze` or `report` (see README.md).
set -u
cd "$(dirname "$0")/.."
ROOT=${ROOT:-runs/protocol_v1}
LOG=${LOG:-runs/logs}
PY=${PYTHON:-python3}
mkdir -p "$LOG"
stamp() { date -u '+%Y-%m-%d %H:%M:%S UTC'; }
echo "[$(stamp)] chain start (commit $(git rev-parse --short HEAD 2>/dev/null || echo unknown))" >> "$LOG/protocol_v1_chain.log"
$PY -m accept_audit.driver train   --root "$ROOT" --runs R1 >> "$LOG/protocol_v1_train_R1.log" 2>&1   || { echo "[$(stamp)] train R1 FAILED" >> "$LOG/protocol_v1_chain.log"; exit 1; }
$PY -m accept_audit.driver cohorts --root "$ROOT" --runs R1 >> "$LOG/protocol_v1_cohorts.log" 2>&1    || { echo "[$(stamp)] cohorts R1 FAILED" >> "$LOG/protocol_v1_chain.log"; exit 1; }
echo "[$(stamp)] R1 trained, cohorts built; NP R1 starts" >> "$LOG/protocol_v1_chain.log"
$PY -m accept_audit.driver np      --root "$ROOT" --runs R1 --workers 2 >> "$LOG/protocol_v1_np_R1.log" 2>&1 || { echo "[$(stamp)] np R1 FAILED" >> "$LOG/protocol_v1_chain.log"; exit 1; }
echo "[$(stamp)] NP R1 complete" >> "$LOG/protocol_v1_chain.log"
$PY -m accept_audit.driver train   --root "$ROOT" --runs R2,R3,R4 >> "$LOG/protocol_v1_train_R234.log" 2>&1 || { echo "[$(stamp)] train R2-R4 FAILED" >> "$LOG/protocol_v1_chain.log"; exit 1; }
$PY -m accept_audit.driver cohorts --root "$ROOT" --runs R2,R3,R4 >> "$LOG/protocol_v1_cohorts.log" 2>&1  || { echo "[$(stamp)] cohorts R2-R4 FAILED" >> "$LOG/protocol_v1_chain.log"; exit 1; }
echo "[$(stamp)] R2-R4 trained, cohorts built; NP R2-R4 starts" >> "$LOG/protocol_v1_chain.log"
$PY -m accept_audit.driver np      --root "$ROOT" --runs R2,R3,R4 --workers 2 >> "$LOG/protocol_v1_np_R234.log" 2>&1 || { echo "[$(stamp)] np R2-R4 FAILED" >> "$LOG/protocol_v1_chain.log"; exit 1; }
echo "[$(stamp)] NP R2-R4 complete; chain finished" >> "$LOG/protocol_v1_chain.log"
