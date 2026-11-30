#!/bin/bash
# Copies the final machine-readable results of a run into results/ (small files only) and writes checksums.
#
#   scripts/export_results.sh [ROOT] [REPORT]      (defaults: runs/protocol_v1, runs/protocol_v1_report)
#
# results/analysis/  <- ROOT/analysis/      (outputs of `analyze`; byte-identical copies)
# results/report/    <- REPORT/             (outputs of `report`: tables, figures, results_macros.tex, manifest)
# results/data/      <- ROOT/data/data_manifest.json, ROOT/data/splits.json   (label counts, file hashes, folds)
# In the copies of report_manifest.json (root) and data_manifest.json (data_dir) the absolute folder is replaced by
# its path relative to the repository; all other files are byte-identical copies.
# results/provenance.json <- ROOT/provenance.json                              (platform, versions, hashes)
# results/exploratory/ is written by scripts/exploratory_round1.py and kept; SHA256SUMS covers all of results/.
# Per-anchor files, features, weights and predictions are not copied.  Replaces these parts of results/.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=${1:-runs/protocol_v1}
REPORT=${2:-runs/protocol_v1_report}
OUT=results
for f in "$ROOT/analysis/R1/results.json" "$ROOT/analysis/seed_average.json" "$ROOT/provenance.json" \
         "$ROOT/data/data_manifest.json" "$ROOT/data/splits.json" "$REPORT/report_manifest.json" "$REPORT/results_macros.tex"; do
  [ -f "$f" ] || { echo "missing: $f" >&2; exit 1; }
done
if head -n 3 "$REPORT/results_macros.tex" | grep -q "SMOKE"; then echo "refusing to export a smoke (synthetic) report" >&2; exit 1; fi
rm -rf "$OUT/analysis" "$OUT/report" "$OUT/data" "$OUT/provenance.json" "$OUT/SHA256SUMS"
mkdir -p "$OUT/report" "$OUT/data"
cp -r "$ROOT/analysis" "$OUT/analysis"
cp "$REPORT"/* "$OUT/report/"
cp "$ROOT/data/data_manifest.json" "$ROOT/data/splits.json" "$OUT/data/"
cp "$ROOT/provenance.json" "$OUT/provenance.json"
# the two fields that record folders of the analysis machine: absolute path -> path relative to the repository
python3 - "$(pwd)" "$OUT/report/report_manifest.json" root "$OUT/data/data_manifest.json" data_dir <<'EOF'
import os, re, sys
repo, args = sys.argv[1], sys.argv[2:]
for path, key in zip(args[::2], args[1::2]):
    text = open(path, encoding="utf-8").read()
    pat = re.compile(r'("%s": ")([^"]*)(")' % key)
    assert len(pat.findall(text)) == 1, f"{path}: field {key} not found once"
    rel = lambda m: m.group(1) + (os.path.relpath(m.group(2), repo) if os.path.isabs(m.group(2)) else m.group(2)) + m.group(3)
    with open(path, "w", encoding="utf-8") as f:
        f.write(pat.sub(rel, text))
EOF
(cd "$OUT" && find . -type f ! -name SHA256SUMS | sed 's#^\./##' | LC_ALL=C sort | xargs sha256sum > SHA256SUMS)
echo "exported $(wc -l < "$OUT/SHA256SUMS") files to $OUT/ (checksums in $OUT/SHA256SUMS)"
