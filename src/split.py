"""Assign train/test membership under the three split schemes.

    python src/split.py              # -> data/processed/splits.tsv

Three schemes x 5 seeds = 15 splits, all saved to disk so every later result is
reproducible without re-running this.

  1 random    StratifiedShuffleSplit. Rows are drawn independently, keeping each
              class's proportion. The optimistic baseline: relatives of a
              training row can land in test.
  2 protein   GroupShuffleSplit on MMseqs2 cluster. Whole clusters move
              together, so no close homologue of a training enzyme is in test.
  3 scaffold  GroupShuffleSplit on Murcko scaffold of the primary substrate.
              Whole scaffold families move together.
  4 reaction40 / reaction60
              GroupShuffleSplit on Butina clusters of the reaction's difference
              fingerprint, at Tanimoto 0.4 and 0.6. Tests whether the reaction
              arm generalises to transformations it has not seen, which scheme 3
              does not: scheme 3 only controls the substrate's ring system, so a
              near-identical transformation on a different scaffold can still
              straddle it. Two thresholds, as a sensitivity check.

Why 5 seeds: a group split moves whole groups, so a single draw can be lucky or
unlucky in ways a random split is not. Averaging over seeds shows whether a
degradation is real or an artefact of one draw.

Known limitation, reported rather than hidden: GroupShuffleSplit cannot
stratify. Keeping groups intact and preserving class proportions are competing
constraints and sklearn honours the first. So the test-set class mix drifts
under schemes 2 and 3, and macro-F1 is sensitive to that. The printed summary
and the saved summary TSV carry each split's class mix so a reader can tell
split difficulty apart from class-mix drift.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit

# scheme name -> grouping column in groups.tsv, or None for a random split
SCHEMES: dict[str, str | None] = {
    "random": None,
    "protein": "protein_cluster",
    "scaffold": "scaffold_group",
    "reaction40": "reaction_group_t40",
    "reaction60": "reaction_group_t60",
}
N_SEEDS = 5
TEST_SIZE = 0.20


def check_row_alignment(groups: pd.DataFrame, features: Path) -> None:
    """Splits are stored as row positions, so the row order must match.

    groups.tsv and features.npz are both built from dataset.tsv in order, but a
    silent mismatch would attach every label to the wrong row, so verify.
    """
    if not features.exists():
        print(f"note: {features} not found, skipping row-alignment check")
        return
    with np.load(features, allow_pickle=True) as d:
        fid = d["master_id"]
    gid = groups["MASTER_ID"].to_numpy(dtype=str)
    if len(fid) != len(gid) or not np.array_equal(fid, gid):
        raise SystemExit(
            f"row order differs between {features} and groups.tsv; "
            f"re-run features.py and cluster.py from the same dataset.tsv"
        )
    print(f"row alignment with {features}: OK ({len(gid)} rows)")


def make_split(
    scheme: str, column: str | None, groups: pd.DataFrame, y: np.ndarray, seed: int
) -> np.ndarray:
    """Returns an array of 'train'/'test' labels, one per row."""
    n = len(y)
    if column is None:
        splitter = StratifiedShuffleSplit(
            n_splits=1, test_size=TEST_SIZE, random_state=seed
        )
        train_idx, test_idx = next(splitter.split(np.zeros(n), y))
    else:
        splitter = GroupShuffleSplit(
            n_splits=1, test_size=TEST_SIZE, random_state=seed
        )
        train_idx, test_idx = next(
            splitter.split(np.zeros(n), y, groups=groups[column])
        )

    assignment = np.empty(n, dtype=object)
    assignment[train_idx] = "train"
    assignment[test_idx] = "test"

    # A group split can in principle leave a class out of test entirely, which
    # makes that class's F1 undefined. Catch it here rather than in train.py.
    missing = set(np.unique(y)) - set(np.unique(y[test_idx]))
    if missing:
        raise SystemExit(
            f"{scheme} seed {seed}: test set has no rows of class "
            f"{sorted(missing)}; macro-F1 would be undefined"
        )
    if column is not None:
        # The whole point of scheme 2 and 3: no group may straddle the split.
        straddle = (
            groups.assign(_a=assignment)
            .groupby(column)["_a"]
            .nunique()
            .gt(1)
            .sum()
        )
        if straddle:
            raise SystemExit(
                f"{scheme} seed {seed}: {straddle} groups straddle the split"
            )
    return assignment


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--groups", type=Path, default=Path("data/processed/groups.tsv"))
    p.add_argument("--features", type=Path,
                   default=Path("data/processed/features.npz"))
    p.add_argument("--out", type=Path, default=Path("data/processed/splits.tsv"))
    p.add_argument("--summary", type=Path,
                   default=Path("results/split_summary.tsv"))
    p.add_argument("--seeds", type=int, default=N_SEEDS)
    a = p.parse_args()

    groups = pd.read_csv(a.groups, sep="\t", dtype=str)
    y = groups["ec_class"].to_numpy(dtype=str)
    print(f"{len(groups)} rows from {a.groups}")
    check_row_alignment(groups, a.features)

    classes = sorted(set(y))
    out = groups[["MASTER_ID", "accession", "ec_class"]].copy()
    rows = []

    for scheme, column in SCHEMES.items():
        for seed in range(a.seeds):
            assignment = make_split(scheme, column, groups, y, seed)
            out[f"{scheme}_s{seed}"] = assignment

            is_test = assignment == "test"
            mix = pd.Series(y[is_test]).value_counts(normalize=True)
            rows.append({
                "scheme": scheme,
                "seed": seed,
                "n_train": int((~is_test).sum()),
                "n_test": int(is_test.sum()),
                "test_frac": round(is_test.mean(), 4),
                "n_groups": (groups[column].nunique() if column else len(groups)),
                **{f"test_pct_ec{c}": round(mix.get(c, 0.0), 4) for c in classes},
            })

    summary = pd.DataFrame(rows)
    print("\n" + summary.to_string(index=False))

    overall = pd.Series(y).value_counts(normalize=True).sort_index()
    print("\noverall class mix: "
          + ", ".join(f"EC {c} {overall[c]:.1%}" for c in classes))
    print("\nmean test fraction by scheme:")
    for scheme, sub in summary.groupby("scheme", sort=False):
        drift = max(
            abs(sub[f"test_pct_ec{c}"].mean() - overall[c]) for c in classes
        )
        print(f"  {scheme:9} {sub.test_frac.mean():.1%} "
              f"(range {sub.test_frac.min():.1%}-{sub.test_frac.max():.1%})  "
              f"max class-mix drift {drift:.1%}")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, sep="\t", index=False)
    print(f"\nwrote   {a.out}  ({len(SCHEMES)} schemes x {a.seeds} seeds)")
    a.summary.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(a.summary, sep="\t", index=False)
    print(f"wrote   {a.summary}")


if __name__ == "__main__":
    main()
