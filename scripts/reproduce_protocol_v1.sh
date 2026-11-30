#!/bin/bash
# Runs the complete pre-registered pipeline (PROTOCOL.md v1.0 + Amendments 1-3) from the raw MIT-BIH files.
#
#   scripts/reproduce_protocol_v1.sh <folder with 100.dat, 100.hea, 100.atr, ...>
#
# The same stage calls as in the reported run (scripts/protocol_v1_chain.sh, protocol_v1_post.sh,
# protocol_v1_final.sh and the two commands run by hand, see README.md), executed one after the other instead of
# partly in parallel.  Every stage is resumable: after an interruption, run the script again.
# About 11-12 h on 2 CPU cores; the Newton-Puiseux stage (`np`) takes almost all of it.
# Outputs: $ROOT (default runs/protocol_v1, about 0.2 GB), $REPORT (default runs/protocol_v1_report).
# PROFILE=smoke selects the reduced sample sizes used for tests on synthetic stand-in data (never a result).
set -euo pipefail
DATA=$(cd "${1:?usage: scripts/reproduce_protocol_v1.sh <MIT-BIH folder>}" && pwd)
cd "$(dirname "$0")/.."
ROOT=${ROOT:-runs/protocol_v1}
REPORT=${REPORT:-runs/protocol_v1_report}
PROFILE=${PROFILE:-protocol}
PY=${PYTHON:-python3}
D() { echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] $*"; $PY -m accept_audit.driver "$@"; }

# label-count-only data stage: beats, released features, file hashes, folds (PROTOCOL §2-§3)
[ -f "$ROOT/data/splits.json" ] || D prepare --data "$DATA" --root "$ROOT" --profile "$PROFILE"
# confirmatory run R1: scoring (no outcome metric is computed before `analyze`)
D train   --root "$ROOT" --runs R1
D cohorts --root "$ROOT" --runs R1
D cheap   --root "$ROOT" --runs R1
D extras  --root "$ROOT" --runs R1
D np      --root "$ROOT" --runs R1 --workers 2
D provenance --root "$ROOT"
# first unblinding: R1 (co-primary comparisons P1, P2 and the decision rule of PROTOCOL §11)
D analyze --root "$ROOT" --runs R1
# replications R2, R3 (training seeds) and R4 (feature configuration F)
D train   --root "$ROOT" --runs R2,R3,R4
D cohorts --root "$ROOT" --runs R2,R3,R4
for r in R2 R3 R4; do D cheap --root "$ROOT" --runs $r; done
D np      --root "$ROOT" --runs R2,R3,R4 --workers 2
D provenance --root "$ROOT"
D analyze --root "$ROOT" --runs R2,R3,R4
# tables, figures and results_macros.tex (reads $ROOT/analysis only)
D report  --root "$ROOT" --out "$REPORT"
