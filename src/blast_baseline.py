"""Nearest-neighbour baseline: predict the EC class of the top BLAST hit.

    python src/blast_baseline.py        # -> results/metrics_blast.json

For each split, a BLAST database is built from the TRAINING sequences only, the
test sequences are searched against it, and each test protein is labelled with
the class of its best hit by bitscore. This is what a biologist would do without
any machine learning, so it is the baseline the learned protein arm has to beat.

Queries with no hit fall back to the most frequent training class, which is what
DummyClassifier does; the no-hit rate is recorded per split, because it is the
interesting part. Under the random split almost every test protein has a close
relative in training. Under protein clustering it should not, by construction.

Sequence ids are row indices, not accessions: 3438 rows carry 3059 distinct
accessions, so accessions are not unique keys.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

SCHEMES = ("random", "protein", "scaffold", "reaction40", "reaction60")


def write_fasta(dest: Path, rows: pd.DataFrame) -> None:
    with dest.open("w") as fh:
        for idx, seq in zip(rows.index, rows["sequence"]):
            fh.write(f">row{idx}\n{seq}\n")


def blast_top_hits(
    train_fa: Path, test_fa: Path, workdir: Path, evalue: float, threads: int
) -> pd.DataFrame:
    """Returns best hit per query: columns query, subject, bitscore, pident."""
    db = workdir / "traindb"
    subprocess.run(
        ["makeblastdb", "-in", str(train_fa), "-dbtype", "prot",
         "-out", str(db)],
        check=True, capture_output=True, text=True,
    )
    out = workdir / "hits.tsv"
    subprocess.run(
        ["blastp", "-query", str(test_fa), "-db", str(db),
         "-outfmt", "6 qseqid sseqid bitscore pident evalue",
         "-evalue", str(evalue),
         # Not -max_target_seqs 1: that returns the first hit found rather than
         # a guaranteed best one. Keep several and take the best bitscore here.
         "-max_target_seqs", "25",
         "-num_threads", str(threads),
         "-out", str(out)],
        check=True, capture_output=True, text=True,
    )
    if out.stat().st_size == 0:
        return pd.DataFrame(columns=["query", "subject", "bitscore", "pident"])
    hits = pd.read_csv(out, sep="\t", header=None,
                       names=["query", "subject", "bitscore", "pident", "evalue"])
    # Deterministic best hit: highest bitscore, ties broken by subject id.
    hits = hits.sort_values(["query", "bitscore", "subject"],
                            ascending=[True, False, True])
    return hits.drop_duplicates("query")[["query", "subject", "bitscore", "pident"]]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dataset", type=Path, default=Path("data/processed/dataset.tsv"))
    p.add_argument("--splits", type=Path, default=Path("data/processed/splits.tsv"))
    p.add_argument("--out", type=Path, default=Path("results/metrics_blast.json"))
    p.add_argument("--predictions", type=Path,
                   default=Path("results/predictions_blast.tsv"),
                   help="per-row predictions for this seed, for error analysis")
    p.add_argument("--pred-seed", type=int, default=0)
    p.add_argument("--schemes", nargs="+", default=list(SCHEMES))
    p.add_argument("--evalue", type=float, default=1e-3)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seeds", type=int, default=5)
    a = p.parse_args()

    for exe in ("makeblastdb", "blastp"):
        if shutil.which(exe) is None:
            sys.exit(f"{exe} not found on PATH. macOS: brew install blast")

    df = pd.read_csv(a.dataset, sep="\t", dtype=str)
    splits = pd.read_csv(a.splits, sep="\t", dtype=str)
    if len(df) != len(splits):
        sys.exit(f"{len(df)} dataset rows vs {len(splits)} split rows")
    if not np.array_equal(df["MASTER_ID"].to_numpy(), splits["MASTER_ID"].to_numpy()):
        sys.exit("dataset.tsv and splits.tsv are not in the same row order")

    y = df["ec_class"].to_numpy(dtype=int)
    classes = sorted(set(y))
    records = []
    pred_rows: list[dict] = []
    t_start = time.time()

    for scheme in a.schemes:
        for seed in range(a.seeds):
            column = f"{scheme}_s{seed}"
            if column not in splits.columns:
                continue
            is_test = (splits[column] == "test").to_numpy()
            train_rows, test_rows = df[~is_test], df[is_test]

            with tempfile.TemporaryDirectory() as tmp:
                tmp = Path(tmp)
                train_fa, test_fa = tmp / "train.fa", tmp / "test.fa"
                write_fasta(train_fa, train_rows)
                write_fasta(test_fa, test_rows)
                t0 = time.time()
                hits = blast_top_hits(train_fa, test_fa, tmp, a.evalue, a.threads)

            # Map query row -> predicted class via the top hit's row.
            hit_class, hit_pident = {}, {}
            for q, s, pid in zip(hits["query"], hits["subject"], hits["pident"]):
                qi, si = int(q[3:]), int(s[3:])
                hit_class[qi] = y[si]
                hit_pident[qi] = pid

            fallback = int(pd.Series(y[~is_test]).mode().iat[0])
            test_idx = np.flatnonzero(is_test)
            y_pred = np.array([hit_class.get(i, fallback) for i in test_idx])
            y_te = y[is_test]
            n_nohit = sum(i not in hit_class for i in test_idx)
            pidents = [hit_pident[i] for i in test_idx if i in hit_pident]

            macro = f1_score(y_te, y_pred, average="macro", labels=classes,
                             zero_division=0)
            prec, rec, f1, support = precision_recall_fscore_support(
                y_te, y_pred, labels=classes, zero_division=0)
            records.append({
                "arm": "protein",
                "scheme": scheme,
                "seed": seed,
                "model": "blast_tophit",
                "n_train": int((~is_test).sum()),
                "n_test": int(is_test.sum()),
                "macro_f1": round(float(macro), 4),
                "accuracy": round(float(accuracy_score(y_te, y_pred)), 4),
                "no_hit_rate": round(n_nohit / len(test_idx), 4),
                "median_pident": round(float(np.median(pidents)), 1) if pidents else None,
                "per_class": {
                    str(c): {"precision": round(float(prec[i]), 4),
                             "recall": round(float(rec[i]), 4),
                             "f1": round(float(f1[i]), 4),
                             "support": int(support[i])}
                    for i, c in enumerate(classes)
                },
                "confusion_matrix": confusion_matrix(
                    y_te, y_pred, labels=classes).tolist(),
                "fit_seconds": round(time.time() - t0, 1),
            })
            if seed == a.pred_seed:
                pred_rows += [
                    {"arm": "protein", "scheme": scheme, "seed": seed,
                     "model": "blast_tophit", "row": int(i),
                     "master_id": df["MASTER_ID"].iat[i],
                     "accession": df["accession"].iat[i],
                     "y_true": int(y[i]), "y_pred": int(pred),
                     "top_hit_pident": hit_pident.get(i),
                     "had_hit": i in hit_class}
                    for i, pred in zip(test_idx, y_pred)
                ]

            identity = f"{np.median(pidents):.0f}%" if pidents else "n/a"
            print(f"  {scheme:11} s{seed} macro-F1 {macro:.3f}  "
                  f"no-hit {n_nohit / len(test_idx):>5.1%}  "
                  f"median identity {identity}")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(
        {"classes": [str(c) for c in classes], "evalue": a.evalue,
         "n_rows": int(len(y)), "results": records}, indent=2))
    print(f"\nwrote   {a.out}  ({len(records)} splits, "
          f"{time.time() - t_start:.0f}s)")
    if pred_rows:
        pd.DataFrame(pred_rows).to_csv(a.predictions, sep="\t", index=False)
        print(f"wrote   {a.predictions}  ({len(pred_rows)} rows, "
              f"seed {a.pred_seed} only)")

    summary = pd.DataFrame([
        {k: r[k] for k in ("scheme", "seed", "macro_f1", "no_hit_rate",
                           "median_pident")}
        for r in records
    ])
    print("\nmean over seeds:")
    print(summary.groupby("scheme", sort=False)[
        ["macro_f1", "no_hit_rate", "median_pident"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
