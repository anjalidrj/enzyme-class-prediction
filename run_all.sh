#!/usr/bin/env bash
# Rebuild everything from scratch: download, clean, featurise, cluster, split,
# train, baseline, report. Expects .venv to exist (see README), and mmseqs and
# blastp on PATH.
#
# Runtime: about 40 minutes, dominated by the BLAST baseline (~30 min for 25
# splits); everything else is a few minutes. Re-running is cheap: fetch.py
# skips files already downloaded unless given --force. Set SKIP_BLAST=1 to
# leave the baseline out.

set -euo pipefail

PY="${PY:-.venv/bin/python}"

stage() { printf '\n\033[1m=== %s\033[0m\n' "$1"; }

stage "1/9  download Rhea tables"
$PY src/fetch.py rhea

stage "2/9  join Rhea, filter reactions, emit accessions to fetch"
$PY src/clean.py candidates

stage "3/9  fetch UniProt sequences"
$PY src/fetch.py sequences

stage "4/9  attach sequences, choose one protein per reaction"
$PY src/clean.py finalize --drop-fragments

stage "5/9  build feature arms"
$PY src/features.py

stage "6/9  cluster proteins (MMseqs2), scaffolds, and transformations"
$PY src/cluster.py

stage "7/9  assign train/test under five split schemes"
$PY src/split.py

stage "8/9  train the grid"
$PY src/train.py

stage "9/9  BLAST top-hit baseline and report"
if [ "${SKIP_BLAST:-0}" = "1" ]; then
  echo "skipped (SKIP_BLAST=1)"
else
  $PY src/blast_baseline.py
fi
$PY src/report.py

printf '\n\033[1mdone\033[0m  see results/report.md and results/*.png\n'
