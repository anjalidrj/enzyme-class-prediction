"""Train every (arm x scheme x seed x model) combination and record metrics.

    python src/train.py             # -> results/metrics.json

Grid: 4 feature arms x 3 split schemes x 5 seeds x 3 models = 180 fits.

Arms
  protein     A   AA + dipeptide composition + length
  reaction    B   Morgan fingerprints: substrate, product, difference
  both        C   A and B concatenated
  reaction_nc B'  B with cofactors stripped, to test how much of B's score
                  comes from NAD(P)H/water/ATP acting as label markers

Models
  dummy       always predicts the most frequent class; the floor a real model
              must beat. Learns nothing, so its score is the baseline.
  logreg      multinomial logistic regression, preceded by StandardScaler
              (centre each feature to mean 0, variance 1) because a linear
              model's coefficients are sensitive to feature scale.
  randomforest  an ensemble of decision trees, each on a random subset of rows
              and features, voting. No scaling: trees split on thresholds, so
              feature scale is irrelevant.

Scaling lives inside an sklearn Pipeline, which chains preprocessing to the
model so the scaler is fit on training rows only. Fitting it on all rows would
leak test-set statistics into training.

class_weight='balanced' up-weights rare classes in inverse proportion to their
frequency. Macro-F1 weights the three classes equally, so the training
objective should too; without it a model can neglect EC 3 (16% of rows) and
still score well on accuracy. Pass --class-weight none to disable.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ARMS = ("protein", "reaction", "both", "reaction_nc")
SCHEMES = ("random", "protein", "scaffold", "reaction40", "reaction60")
MODELS = ("dummy", "logreg", "randomforest")


def build_arm(name: str, data) -> np.ndarray:
    """Materialise one feature arm. 'both' is concatenated here, not stored."""
    if name == "protein":
        return data["X_protein"]
    if name == "reaction":
        return data["X_reaction"]
    if name == "reaction_nc":
        return data["X_reaction_nocofactor"]
    if name == "both":
        return np.hstack([data["X_protein"], data["X_reaction"]])
    if name == "both_nc":
        return np.hstack([data["X_protein"], data["X_reaction_nocofactor"]])
    raise ValueError(f"unknown arm: {name}")


def build_model(name: str, seed: int, class_weight: str | None):
    if name == "dummy":
        # No class_weight: the floor should be the genuinely naive baseline.
        return DummyClassifier(strategy="most_frequent")
    if name == "logreg":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=3000, class_weight=class_weight, random_state=seed
            ),
        )
    if name == "randomforest":
        return RandomForestClassifier(
            n_estimators=300,
            class_weight=class_weight,
            random_state=seed,
            n_jobs=2,  # higher copies the matrix per worker and risks OOM
        )
    raise ValueError(f"unknown model: {name}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--features", type=Path,
                   default=Path("data/processed/features.npz"))
    p.add_argument("--splits", type=Path, default=Path("data/processed/splits.tsv"))
    p.add_argument("--out", type=Path, default=Path("results/metrics.json"))
    p.add_argument("--predictions", type=Path,
                   default=Path("results/predictions.tsv"))
    p.add_argument("--arms", nargs="+", default=list(ARMS))
    p.add_argument("--models", nargs="+", default=list(MODELS))
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--class-weight", default="balanced",
                   choices=["balanced", "none"])
    p.add_argument("--pred-seed", type=int, default=0,
                   help="save per-row predictions for this seed only")
    a = p.parse_args()

    class_weight = None if a.class_weight == "none" else "balanced"

    splits = pd.read_csv(a.splits, sep="\t", dtype=str)
    data = np.load(a.features, allow_pickle=True)
    # EC top-level classes are stored as strings but used here as ints:
    # sklearn 1.9.1's RandomForest rejects class_weight='balanced' with string
    # labels ("The classes, [1, 2, 3], are not in class_weight"), while
    # LogisticRegression accepts them. Ints work for both.
    y = data["y"].astype(int)
    if len(y) != len(splits):
        raise SystemExit(f"{len(y)} feature rows vs {len(splits)} split rows")
    classes = sorted(set(y))
    print(f"{len(y)} rows | classes {classes} | class_weight={class_weight}")

    records: list[dict] = []
    pred_rows: list[dict] = []
    t_start = time.time()

    for arm in a.arms:
        X = build_arm(arm, data)
        print(f"\n=== arm {arm}: {X.shape}")
        for scheme in SCHEMES:
            for seed in range(a.seeds):
                column = f"{scheme}_s{seed}"
                is_test = (splits[column] == "test").to_numpy()
                X_tr, X_te = X[~is_test], X[is_test]
                y_tr, y_te = y[~is_test], y[is_test]

                for model_name in a.models:
                    t0 = time.time()
                    model = build_model(model_name, seed, class_weight)
                    model.fit(X_tr, y_tr)
                    y_pred = model.predict(X_te)

                    macro_f1 = f1_score(y_te, y_pred, average="macro",
                                        labels=classes, zero_division=0)
                    prec, rec, f1, support = precision_recall_fscore_support(
                        y_te, y_pred, labels=classes, zero_division=0
                    )
                    records.append({
                        "arm": arm,
                        "scheme": scheme,
                        "seed": seed,
                        "model": model_name,
                        "n_train": int((~is_test).sum()),
                        "n_test": int(is_test.sum()),
                        "macro_f1": round(float(macro_f1), 4),
                        "accuracy": round(float(accuracy_score(y_te, y_pred)), 4),
                        "per_class": {
                            str(c): {"precision": round(float(prec[i]), 4),
                                "recall": round(float(rec[i]), 4),
                                "f1": round(float(f1[i]), 4),
                                "support": int(support[i])}
                            for i, c in enumerate(classes)
                        },
                        # Rows are true classes, columns predicted, in `classes` order.
                        "confusion_matrix": confusion_matrix(
                            y_te, y_pred, labels=classes
                        ).tolist(),
                        "fit_seconds": round(time.time() - t0, 1),
                    })
                    if seed == a.pred_seed:
                        idx = np.flatnonzero(is_test)
                        pred_rows += [
                            {"arm": arm, "scheme": scheme, "seed": seed,
                             "model": model_name, "row": int(r),
                             "master_id": splits["MASTER_ID"].iat[r],
                             "accession": splits["accession"].iat[r],
                             "y_true": int(t), "y_pred": int(pr)}
                            for r, t, pr in zip(idx, y_te, y_pred)
                        ]
                    print(f"  {scheme:9} s{seed} {model_name:13} "
                          f"macro-F1 {macro_f1:.3f}  "
                          f"({time.time() - t0:.1f}s)")
        del X

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(
        {"class_weight": a.class_weight, "classes": [str(c) for c in classes],
         "n_rows": int(len(y)), "results": records}, indent=2))
    print(f"\nwrote   {a.out}  ({len(records)} fits, "
          f"{time.time() - t_start:.0f}s total)")

    if pred_rows:
        pd.DataFrame(pred_rows).to_csv(a.predictions, sep="\t", index=False)
        print(f"wrote   {a.predictions}  ({len(pred_rows)} rows, "
              f"seed {a.pred_seed} only, for error analysis)")

    # Headline table: mean macro-F1 over seeds, so one lucky split cannot
    # carry a cell.
    df = pd.DataFrame([{k: r[k] for k in
                        ("arm", "scheme", "model", "seed", "macro_f1")}
                       for r in records])
    print("\nmean macro-F1 over seeds (+- spread across seeds):")
    for model_name in a.models:
        sub = df[df.model == model_name]
        # reindex so a single-seed run (std all NaN, columns dropped by pandas)
        # still prints instead of raising KeyError
        mean = sub.pivot_table(index="arm", columns="scheme",
                               values="macro_f1", aggfunc="mean"
                               ).reindex(columns=list(SCHEMES))
        std = sub.pivot_table(index="arm", columns="scheme",
                              values="macro_f1", aggfunc="std"
                              ).reindex(index=mean.index, columns=list(SCHEMES))
        print(f"\n  {model_name}")
        for arm in [x for x in a.arms if x in mean.index]:
            cells = []
            for s in SCHEMES:
                m, sd = mean.loc[arm, s], std.loc[arm, s]
                if pd.isna(m):
                    continue
                spread = "      " if pd.isna(sd) else f"+-{sd:.3f}"
                cells.append(f"{s} {m:.3f}{spread}")
            print(f"    {arm:12} {'  '.join(cells)}")


if __name__ == "__main__":
    main()
