# Copyright (c) 2026 Piotr Migus
# This code is licensed under the MIT License.
# See the LICENSE file in the repository root for full license information.
"""Command-line driver of the pre-registered pipeline (PROTOCOL.md v1.0 with Amendments 1-3).

    python -m accept_audit.driver prepare    --data mit-bih --root results/protocol_v1
    python -m accept_audit.driver train      --root results/protocol_v1 [--runs R1]
    python -m accept_audit.driver cohorts    --root results/protocol_v1 [--runs R1]
    python -m accept_audit.driver cheap      --root results/protocol_v1 [--runs R1]
    python -m accept_audit.driver extras     --root results/protocol_v1 [--runs R1]
    python -m accept_audit.driver np         --root results/protocol_v1 [--runs R1] --workers 2 [--max-seconds 3000]
    python -m accept_audit.driver status     --root results/protocol_v1
    python -m accept_audit.driver provenance --root results/protocol_v1
    python -m accept_audit.driver analyze    --root results/protocol_v1 [--runs R1]
    python -m accept_audit.driver report     --root results/protocol_v1 --out paper_assets

``prepare`` ... ``provenance`` never read an error label together with a score; ``analyze`` is the
only outcome-bearing stage and refuses a run whose scoring is incomplete.  All stages are
resumable; ``np`` can be interrupted and restarted at any time.
"""
from __future__ import annotations

import argparse
import json
import sys


def _runs(s):
    return [r.strip() for r in s.split(",") if r.strip()] if s else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="accept_audit.driver", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare"); p.add_argument("--data", required=True); p.add_argument("--root", required=True)
    p.add_argument("--profile", default="protocol", choices=["protocol", "smoke"])
    for name in ("train", "cohorts", "cheap", "extras", "status"):
        p = sub.add_parser(name); p.add_argument("--root", required=True); p.add_argument("--runs", default="")
    p = sub.add_parser("np"); p.add_argument("--root", required=True); p.add_argument("--runs", default="")
    p.add_argument("--workers", type=int, default=2); p.add_argument("--max-seconds", type=float, default=0.0)
    p = sub.add_parser("provenance"); p.add_argument("--root", required=True)
    p = sub.add_parser("analyze"); p.add_argument("--root", required=True); p.add_argument("--runs", default="")
    p = sub.add_parser("report"); p.add_argument("--root", required=True); p.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    from . import pipeline as P

    if a.cmd == "prepare":
        P.stage_prepare(a.data, a.root, a.profile)
    elif a.cmd == "train":
        P.stage_train(a.root, _runs(a.runs))
    elif a.cmd == "cohorts":
        P.stage_cohorts(a.root, _runs(a.runs))
    elif a.cmd == "cheap":
        P.stage_cheap(a.root, _runs(a.runs))
    elif a.cmd == "extras":
        P.stage_extras(a.root, _runs(a.runs))
    elif a.cmd == "provenance":
        from . import provenance as PV
        info = PV.write_provenance(a.root)
        print(json.dumps({"runs": {r: len(v["splits"]) for r, v in info["runs"].items()}, "data": info["data"]}, indent=2))
    elif a.cmd == "np":
        st = P.stage_np(a.root, workers=a.workers, max_seconds=a.max_seconds, runs=_runs(a.runs))
        print(json.dumps(st, indent=2))
    elif a.cmd == "status":
        print(json.dumps(P.np_status(a.root, _runs(a.runs)), indent=2))
    elif a.cmd == "analyze":
        from . import analysis as A
        A.analyze(a.root, _runs(a.runs))
    elif a.cmd == "report":
        from . import report as R
        R.make_report(a.root, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
