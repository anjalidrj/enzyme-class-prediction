#!/usr/bin/env bash
# Rebuild everything from scratch: download, clean, featurise, cluster, split,
# train, report. Expects .venv to exist (see README) and mmseqs on PATH.
#
# Runtime: a few minutes, dominated by the UniProt fetch (~8700 accessions)
# and the 300 model fits. Re-running is cheap: fetch.py skips files already
# downloaded unless given --force.

set -euo pipefail

PY="${PY:-.venv/bin/python}"

stage() { printf '\n\033[1m=== %s\033[0m\n' "$1"; }

stage "1/8  download Rhea tables"
$PY src/fetch.py rhea

stage "2/8  join Rhea, filter reactions, emit accessions to fetch"
$PY src/clean.py candidates

stage "3/8  fetch UniProt sequences"
$PY src/fetch.py sequences

stage "4/8  attach sequences, choose one protein per reaction"
$PY src/clean.py finalize --drop-fragments

stage "5/8  build feature arms"
$PY src/features.py

stage "6/8  cluster proteins (MMseqs2), scaffolds, and transformations"
$PY src/cluster.py

stage "7/8  assign train/test under five split schemes"
$PY src/split.py

stage "8/8  train the grid and write the report"
$PY src/train.py
$PY src/report.py

printf '\n\033[1mdone\033[0m  see results/report.md and results/*.png\n'
