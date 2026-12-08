"""Turn results/metrics.json into tables and figures.

    python src/report.py            # -> results/report.md, results/*.png

Outputs
  report.md                 headline macro-F1 tables, degradation deltas,
                            per-class precision/recall
  table_macro_f1.tsv        the headline table, machine-readable
  table_per_class.tsv       per-class metrics, machine-readable
  macro_f1_by_split.png     macro-F1 per arm across the five split schemes
  confusion_<arm>.png       confusion matrices, one panel per split scheme

Confusion matrices are summed over the five seeds and then row-normalised, so
each row shows what fraction of that true class was predicted as each class.
Row-normalised means the diagonal is recall. Summing before normalising stops a
small test set from one seed carrying the same weight as a large one.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # no display needed; write straight to PNG
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

# Palette: the data-viz reference default, used unchanged and in slot order.
SURFACE = "#ffffff"
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e8e8e8"
# Categorical slots 1-5 (blue, orange, aqua, yellow, magenta), in the
# documented order; slot 5 is the BLAST baseline, the four arms take 1-4.
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac")
BASELINE_COLOUR = SERIES[4]
# Sequential blue ramp, steps 100 -> 700, for magnitude (confusion cells).
BLUE_RAMP = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced",
             "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96",
             "#0e3d7e"]
SEQ_CMAP = LinearSegmentedColormap.from_list("seq_blue", BLUE_RAMP)

ARM_LABELS = {
    "protein": "A protein",
    "reaction": "B reaction",
    "both": "C both",
    "reaction_nc": "B' no cofactors",
}
SCHEME_LABELS = {
    "random": "random",
    "protein": "protein\nclustered",
    "scaffold": "scaffold\nclustered",
    "reaction40": "reaction\nT=0.4",
    "reaction60": "reaction\nT=0.6",
}
CLASS_LABELS = {"1": "EC 1\noxidoreductase", "2": "EC 2\ntransferase",
                "3": "EC 3\nhydrolase"}


def load(path: Path, extra: Path | None = None) -> tuple[pd.DataFrame, list[str], list[dict]]:
    blob = json.loads(path.read_text())
    records = blob["results"]
    # The BLAST baseline is produced by a separate script (it needs raw
    # sequences, not feature matrices) but shares the record schema.
    if extra is not None and extra.exists():
        records = records + json.loads(extra.read_text())["results"]
        print(f"merged BLAST baseline from {extra}")
    flat = pd.DataFrame([
        {k: r[k] for k in ("arm", "scheme", "seed", "model",
                           "macro_f1", "accuracy", "n_test")}
        for r in records
    ])
    return flat, blob["classes"], records


def macro_f1_table(flat: pd.DataFrame, model: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    sub = flat[flat.model == model]
    arms = [a for a in ARM_LABELS if a in set(sub.arm)]
    schemes = [s for s in SCHEME_LABELS if s in set(sub.scheme)]
    mean = sub.pivot_table(index="arm", columns="scheme", values="macro_f1",
                           aggfunc="mean").reindex(index=arms, columns=schemes)
    std = sub.pivot_table(index="arm", columns="scheme", values="macro_f1",
                          aggfunc="std").reindex(index=arms, columns=schemes)
    return mean, std


def md_table(mean: pd.DataFrame, std: pd.DataFrame) -> str:
    header = "| arm | " + " | ".join(
        SCHEME_LABELS[c].replace("\n", " ") for c in mean.columns) + " |"
    rule = "|---" * (len(mean.columns) + 1) + "|"
    lines = [header, rule]
    for arm in mean.index:
        cells = " | ".join(
            f"{mean.loc[arm, c]:.3f} ±{std.loc[arm, c]:.3f}"
            for c in mean.columns
        )
        lines.append(f"| {ARM_LABELS[arm]} | {cells} |")
    return "\n".join(lines)


def per_class_table(records: list[dict], classes: list[str], model: str) -> pd.DataFrame:
    rows = []
    for r in records:
        if r["model"] != model:
            continue
        for c in classes:
            pc = r["per_class"][c]
            rows.append({"arm": r["arm"], "scheme": r["scheme"], "seed": r["seed"],
                         "ec_class": c, **pc})
    df = pd.DataFrame(rows)
    return (df.groupby(["arm", "scheme", "ec_class"])
              [["precision", "recall", "f1", "support"]]
              .mean().round(3).reset_index())


def plot_macro_f1(mean: pd.DataFrame, std: pd.DataFrame, floor: float,
                  dest: Path, model: str,
                  blast: tuple[pd.Series, pd.Series] | None = None) -> None:
    """One line per arm across the split schemes, with seed spread as error bars."""
    fig, ax = plt.subplots(figsize=(9.2, 5.2), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    x = np.arange(len(mean.columns))

    ends = []
    for i, arm in enumerate(mean.index):
        colour = SERIES[i % len(SERIES)]
        y = mean.loc[arm].to_numpy(dtype=float)
        e = std.loc[arm].to_numpy(dtype=float)
        ax.errorbar(x, y, yerr=e, color=colour, linewidth=2, linestyle="-",
                    marker="o", markersize=8, markeredgecolor=SURFACE,
                    markeredgewidth=2, capsize=3, elinewidth=1.5,
                    label=ARM_LABELS[arm], zorder=3)
        ends.append([float(y[-1]), ARM_LABELS[arm]])

    if blast is not None:
        b_mean, b_std = blast
        b_mean = b_mean.reindex(mean.columns)
        b_std = b_std.reindex(mean.columns)
        # Dashed, because this is a baseline rather than a feature arm.
        ax.errorbar(x, b_mean.to_numpy(dtype=float),
                    yerr=b_std.to_numpy(dtype=float),
                    color=BASELINE_COLOUR,
                    linewidth=2, linestyle=(0, (5, 2)), marker="s", markersize=8,
                    markeredgecolor=SURFACE, markeredgewidth=2, capsize=3,
                    elinewidth=1.5, label="BLAST top-hit (sequence)", zorder=4)
        ends.append([float(b_mean.iloc[-1]), "BLAST top-hit"])

    # Direct labels at the right end: four slots include hues below 3:1 on a
    # light surface, so identity must not rest on colour alone. Nudge labels
    # apart where two arms finish at nearly the same value, or they overprint.
    ends.sort(key=lambda t: -t[0])
    min_gap = 0.045
    for i in range(1, len(ends)):
        if ends[i - 1][0] - ends[i][0] < min_gap:
            ends[i][0] = ends[i - 1][0] - min_gap
    for y_label, text in ends:
        ax.annotate(text, (x[-1], y_label), xytext=(10, 0),
                    textcoords="offset points", va="center",
                    color=TEXT_PRIMARY, fontsize=9)

    ax.axhline(floor, color=TEXT_SECONDARY, linewidth=1, linestyle=(0, (4, 3)),
               zorder=1)
    ax.annotate(f"dummy floor {floor:.2f}", (0, floor), xytext=(0, -14),
                textcoords="offset points", color=TEXT_SECONDARY, fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels([SCHEME_LABELS[c] for c in mean.columns],
                       color=TEXT_SECONDARY, fontsize=9)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("macro-F1", color=TEXT_SECONDARY, fontsize=10)
    ax.set_title(f"Macro-F1 by feature arm and split scheme ({model}, "
                 f"mean of 5 seeds)", color=TEXT_PRIMARY, fontsize=12,
                 loc="left", pad=14)
    ax.tick_params(colors=TEXT_SECONDARY, length=0)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.legend(frameon=False, loc="lower left", fontsize=9,
              labelcolor=TEXT_PRIMARY, ncol=2)
    ax.set_xlim(-0.3, len(x) - 0.3 + 0.55)

    fig.tight_layout()
    fig.savefig(dest, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def plot_confusion(records: list[dict], classes: list[str], arm: str,
                   model: str, dest: Path) -> None:
    """One panel per split scheme; cells are row-normalised (diagonal = recall)."""
    schemes = [s for s in SCHEME_LABELS
               if any(r["scheme"] == s and r["arm"] == arm and r["model"] == model
                      for r in records)]
    fig, axes = plt.subplots(1, len(schemes),
                             figsize=(3.3 * len(schemes), 3.9),
                             facecolor=SURFACE)
    axes = np.atleast_1d(axes)

    for ax, scheme in zip(axes, schemes):
        total = np.zeros((len(classes), len(classes)), dtype=float)
        for r in records:
            if (r["arm"], r["scheme"], r["model"]) == (arm, scheme, model):
                total += np.array(r["confusion_matrix"], dtype=float)
        counts = total.copy()
        with np.errstate(invalid="ignore", divide="ignore"):
            norm = total / total.sum(axis=1, keepdims=True)
        norm = np.nan_to_num(norm)

        ax.imshow(norm, cmap=SEQ_CMAP, vmin=0, vmax=1)
        ax.set_facecolor(SURFACE)
        for i in range(len(classes)):
            for j in range(len(classes)):
                # Text sits on the mark, so it flips to the surface colour on
                # dark cells to stay legible.
                ax.text(j, i, f"{norm[i, j]:.0%}\n{int(counts[i, j])}",
                        ha="center", va="center", fontsize=8.5,
                        color=SURFACE if norm[i, j] > 0.55 else TEXT_PRIMARY)
        ax.set_xticks(range(len(classes)))
        ax.set_yticks(range(len(classes)))
        ax.set_xticklabels([c.split("\n")[0] for c in
                            (CLASS_LABELS[k] for k in classes)],
                           color=TEXT_SECONDARY, fontsize=9)
        ax.set_yticklabels([c.split("\n")[0] for c in
                            (CLASS_LABELS[k] for k in classes)],
                           color=TEXT_SECONDARY, fontsize=9)
        ax.set_title(SCHEME_LABELS[scheme].replace("\n", " "),
                     color=TEXT_PRIMARY, fontsize=10)
        ax.tick_params(length=0)
        for side in ax.spines:
            ax.spines[side].set_visible(False)

    axes[0].set_ylabel("true class", color=TEXT_SECONDARY, fontsize=9)
    fig.supxlabel("predicted class", color=TEXT_SECONDARY, fontsize=9, y=0.04)
    fig.suptitle(f"Confusion matrices: arm {ARM_LABELS[arm]} ({model}, "
                 f"5 seeds pooled, row-normalised)",
                 color=TEXT_PRIMARY, fontsize=12, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.05, 1, 0.94))
    fig.savefig(dest, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--metrics", type=Path, default=Path("results/metrics.json"))
    p.add_argument("--blast-metrics", type=Path,
                   default=Path("results/metrics_blast.json"),
                   help="merged in if present")
    p.add_argument("--outdir", type=Path, default=Path("results"))
    p.add_argument("--model", default="randomforest",
                   help="model used for figures and the headline table")
    a = p.parse_args()

    flat, classes, records = load(a.metrics, a.blast_metrics)
    a.outdir.mkdir(parents=True, exist_ok=True)
    print(f"{len(records)} fits | models {sorted(set(flat.model))}")

    floor = float(flat[flat.model == "dummy"].macro_f1.mean())
    mean, std = macro_f1_table(flat, a.model)

    blast = None
    has_blast = "blast_tophit" in set(flat.model)
    if has_blast:
        b = flat[flat.model == "blast_tophit"]
        blast = (b.groupby("scheme").macro_f1.mean(),
                 b.groupby("scheme").macro_f1.std())

    # --- figures ---
    fig_path = a.outdir / "macro_f1_by_split.png"
    plot_macro_f1(mean, std, floor, fig_path, a.model, blast)
    print(f"wrote   {fig_path}")
    for arm in mean.index:
        dest = a.outdir / f"confusion_{arm}.png"
        plot_confusion(records, classes, arm, a.model, dest)
        print(f"wrote   {dest}")
    if has_blast:
        dest = a.outdir / "confusion_blast_tophit.png"
        plot_confusion(records, classes, "protein", "blast_tophit", dest)
        print(f"wrote   {dest}")

    # --- tables ---
    per_class = per_class_table(records, classes, a.model)
    (a.outdir / "table_per_class.tsv").write_text(
        per_class.to_csv(sep="\t", index=False))
    flat.to_csv(a.outdir / "table_macro_f1.tsv", sep="\t", index=False)
    print(f"wrote   {a.outdir / 'table_per_class.tsv'}")
    print(f"wrote   {a.outdir / 'table_macro_f1.tsv'}")

    # --- report.md ---
    lines = ["# Results", "",
             f"Macro-F1, mean of 5 seeds ± standard deviation across seeds. "
             f"Dummy floor {floor:.3f}.", ""]
    for model in ("randomforest", "logreg"):
        if model not in set(flat.model):
            continue
        m, s = macro_f1_table(flat, model)
        lines += [f"## {model}", "", md_table(m, s), ""]

    if has_blast:
        b = flat[flat.model == "blast_tophit"]
        extra = pd.DataFrame([
            {"scheme": r["scheme"], "no_hit_rate": r["no_hit_rate"],
             "median_pident": r["median_pident"]}
            for r in records if r["model"] == "blast_tophit"
        ])
        lines += ["## BLAST top-hit baseline", "",
                  "Nearest-neighbour: each test protein takes the class of its "
                  "best BLAST hit against a database built from training rows "
                  "only. Queries with no hit fall back to the most frequent "
                  "training class.", "",
                  "| scheme | macro-F1 | no-hit rate | median identity of top hit |",
                  "|---|---|---|---|"]
        gm = b.groupby("scheme").macro_f1.agg(["mean", "std"])
        ge = extra.groupby("scheme")[["no_hit_rate", "median_pident"]].mean()
        for scheme in [s for s in SCHEME_LABELS if s in gm.index]:
            lines.append(
                f"| {SCHEME_LABELS[scheme].replace(chr(10), ' ')} "
                f"| {gm.loc[scheme, 'mean']:.3f} ±{gm.loc[scheme, 'std']:.3f} "
                f"| {ge.loc[scheme, 'no_hit_rate']:.1%} "
                f"| {ge.loc[scheme, 'median_pident']:.0f}% |")
        lines.append("")

    lines += ["## Degradation from the random split", "",
              f"Change in macro-F1 relative to the random split ({a.model}). "
              f"Negative means the harder split hurt.", ""]
    base = mean["random"]
    deltas = mean.drop(columns=["random"]).sub(base, axis=0)
    header = "| arm | " + " | ".join(
        SCHEME_LABELS[c].replace("\n", " ") for c in deltas.columns) + " |"
    lines += [header, "|---" * (len(deltas.columns) + 1) + "|"]
    for arm in deltas.index:
        cells = " | ".join(f"{deltas.loc[arm, c]:+.3f}" for c in deltas.columns)
        lines.append(f"| {ARM_LABELS[arm]} | {cells} |")
    lines.append("")

    lines += ["## Per-class metrics", "",
              f"{a.model}, mean of 5 seeds.", ""]
    for arm in mean.index:
        lines += [f"### arm {ARM_LABELS[arm]}", "",
                  "| scheme | class | precision | recall | F1 | support |",
                  "|---|---|---|---|---|---|"]
        sub = per_class[per_class.arm == arm]
        for scheme in mean.columns:
            for _, row in sub[sub.scheme == scheme].iterrows():
                lines.append(
                    f"| {SCHEME_LABELS[scheme].replace(chr(10), ' ')} "
                    f"| EC {row.ec_class} | {row.precision:.3f} "
                    f"| {row.recall:.3f} | {row.f1:.3f} | {row.support:.0f} |")
        lines.append("")

    (a.outdir / "report.md").write_text("\n".join(lines) + "\n")
    print(f"wrote   {a.outdir / 'report.md'}")

    print("\nheadline macro-F1 (" + a.model + "):")
    print(mean.round(3).to_string())


if __name__ == "__main__":
    main()
