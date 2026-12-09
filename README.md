# Enzyme class prediction: how much does the split scheme matter?

Predicts the **broad enzyme class** of a reaction — EC 1 (oxidoreductase),
EC 2 (transferase) or EC 3 (hydrolase) — from protein sequence features,
reaction structure features, or both.

**The classifier is not the point.** The point is a benchmark of how much
reported performance depends on how you split the data. The same model and the
same features score very differently depending on whether test examples are
genuinely unfamiliar, and the size of that gap differs by feature type.

This predicts 3 broad classes. It does **not** predict enzyme function, EC
subclass, or substrate specificity.

*New to machine learning? Start with
[README_FOR_BIOLOGISTS.md](README_FOR_BIOLOGISTS.md), which covers the same
project without assuming any ML background.*

## Result

Macro-F1, RandomForest, mean of 5 seeds. Dummy baseline 0.21–0.22 as a
per-scheme mean (0.16–0.26 across individual splits).

| feature arm | random | protein clustered | scaffold clustered | reaction T=0.4 | reaction T=0.6 |
|---|---|---|---|---|---|
| A protein | 0.590 | **0.397** | 0.542 | 0.471 | 0.536 |
| B reaction | 0.975 | 0.963 | 0.968 | 0.967 | 0.954 |
| C both | 0.969 | 0.950 | 0.966 | 0.959 | 0.946 |
| B′ reaction, cofactors stripped | 0.911 | 0.874 | 0.873 | **0.827** | 0.832 |
| BLAST top-hit (sequence, no ML) | 0.852 | **0.750** | 0.818 | 0.716 | 0.784 |

![macro-F1 by arm and split scheme](results/macro_f1_by_split.png)

Four findings. Every number below is measured and reproducible from
`results/`; paragraphs marked ***Interpretation*** are arguments about what
those numbers mean, and are open to disagreement.

**1. Sequence composition features do not survive the removal of homology.**
Arm A falls 0.590 → 0.397 when proteins above 30% sequence identity are forced
onto the same side of the split — most of the way back to the 0.215 floor. The
confusion matrices show this is not a uniform decline: EC 3 recall collapses
from 27% to **5%**, with 54% of hydrolases predicted as oxidoreductases. The
model does not get uniformly worse, it abandons the smallest class.

**2. BLAST beats the learned protein arm everywhere, by a lot.** A plain
nearest-neighbour baseline — take the EC class of the best BLAST hit against a
database of training sequences only — scores 0.750 under protein clustering,
against arm A's 0.397. It does this while falling back to the majority class
for a quarter of queries that have no hit at all.

The measured context: median top-hit identity under protein clustering is 29%,
right at the 30% cutoff, so clustering removed *close* relatives but left
*detectable* ones.

***Interpretation.*** The gap is a representation problem. Amino-acid and
dipeptide composition discard residue *order* and keep only a global summary,
whereas alignment compares actual positions. On that reading **arm A is a weak
model of a tractable problem**, not evidence that sequence cannot predict EC
class, and a fair ML comparison would need order-preserving features — profiles,
k-mer embeddings, or a pretrained protein language model — all deliberately out
of scope here.

**3. Reaction features do survive it.** Arm B holds 0.975 → 0.967 under
transformation clustering, a drop within the seed-to-seed spread (±0.011).

How much harder that split actually is, measured as the similarity between each
test reaction and its *nearest* training reaction:

| split | median nearest | identical transformation in training |
|---|---|---|
| random | 0.80 | **41.4%** |
| scaffold clustered | 0.52 | 20.5% |
| reaction T=0.4 | 0.38 | **0.0%** |

So the random split hands the model an exactly matching transformation for 41%
of its test set, and the transformation-clustered split hands it none. Arm B
scores the same either way.

(Butina assigns each reaction to a cluster centroid, which does not guarantee
pairwise separation: 37% of test reactions still have *some* training reaction
at ≥0.4 similarity, though only 3.3% above 0.8. The split removes near-duplicate
chemistry, not all similarity.)

Supporting measurement: clustering reactions by transformation similarity puts
62–87% of rows into single-class groups, against 39% for substrate-scaffold
groups.

***Interpretation.*** This is *not* mainly a sign of a strong model. EC class is
substantially a **definition** of reaction type — a hydrolase cleaves a bond by
adding the elements of water across it, a transferase moves a group from a donor
to an acceptor — and the difference fingerprint sees that transformation
directly. On that reading the label is close to a function of the feature, so
the task is nearly saturated from the reaction side, and the right claim is
"this task is easy from reaction structure" rather than "this model is good".

**4. Part of that robustness is cofactor identity.** Stripping cofactors
(arm B′) costs little on the random split (0.975 → 0.911) but much more on the
transformation-clustered splits (0.967 → 0.827).

Supporting measurements: a coenzyme A-like thioester appears in 16.0% of EC 2
reactions against 5.3% of EC 1 ones, and 69% of EC 1 reactions use NAD(P), FAD
or FMN — so cofactor identity does carry class information. Arm B's single
largest confusion is nine CoA-bearing desaturases called transferases.

***Interpretation.*** Arm B partly uses cofactors as class markers, and once
they are removed it depends more on having seen the specific transformation
before. The size of the B′ drop under transformation clustering, and the
desaturase errors, are consistent with that but do not prove it: an alternative
reading is that stripping cofactors simply removes a large share of each
fingerprint (median nonzero features fall from 187 to 94), leaving less signal
of any kind.

Per-class metrics, degradation deltas and confusion matrices:
[results/report.md](results/report.md). Written analysis of *how* each approach
fails, by EC subclass: [ERROR_ANALYSIS.md](ERROR_ANALYSIS.md) — including the
finding that BLAST is 86–100% accurate whenever it finds any hit at all, so its
weakness is coverage rather than accuracy.

## Dataset

3,438 rows, one per Rhea reaction, each carrying both a reaction SMILES and a
reviewed UniProt sequence, so all feature arms are compared on identical rows.

| EC 1 | EC 2 | EC 3 |
|---|---|---|
| 1,633 | 1,240 | 565 |

Built from [Rhea](https://www.rhea-db.org/) (`rhea2ec`, `rhea-reaction-smiles`,
`rhea2uniprot_sprot`) joined to UniProt sequences over REST.

One schema detail worth recording, since it is not obvious from the file names:
Rhea gives each reaction a *master* ID plus directional IDs at master+1, +2, +3.
**EC numbers attach only to master IDs; reaction SMILES only to directional
IDs**, so the join goes through master+1. Also, `rhea-reaction-smiles.tsv` has
no header row.

Filters, in order, with cost:

| filter | reactions remaining |
|---|---|
| master reactions with an EC | 7,711 |
| EC maps to a single top-level class | 7,708 |
| restricted to EC 1/2/3 | 6,136 |
| has a reaction SMILES | 5,909 |
| no `*` (generic R-group / polymer stub) | 4,387 |
| RDKit-parseable | 4,387 |
| has a reviewed UniProt protein with a usable sequence | 3,438 |

The `*` filter is the costliest *cleaning* step, removing 1,522 reactions whose
SMILES carry placeholder atoms, so their fingerprints and scaffolds would not be
chemically meaningful. (Restricting to EC 1/2/3 removes more — 1,572 — but that
is a scope decision rather than data cleaning.)

**One row per reaction**, not per (protein, reaction) pair. Joining proteins to
the EC 1/2/3 reactions gives 182,750 pairs over only 4,950 distinct reactions, so pair-level sampling would place the
same reaction SMILES in both train and test. Each reaction keeps one
representative protein, chosen with a fixed seed from a pool of up to 5
candidates, preferring those with a complete, standard-residue sequence.

## Features

No protein names, EC strings, GO terms or annotation text are used anywhere —
only the amino-acid sequence and the reaction SMILES.

- **A, protein (421)** — amino-acid composition (20) + dipeptide composition
  (400, the frequency of each ordered residue pair) + sequence length.
- **B, reaction (3,072)** — count-based Morgan fingerprints (which circular atom
  neighbourhoods appear, and how many times) of the substrate side, the product
  side, and the difference. Counts rather than bits, so `product − substrate`
  preserves how many copies of a substructure changed.
- **C, both** — A and B concatenated, built at train time rather than stored.
- **B′, reaction without cofactors** — B with 33 listed species removed across
  three tiers: ubiquitous small molecules (H⁺, water, O₂, CO₂, phosphate,
  diphosphate, ammonium, H₂O₂), redox cofactors (NAD(P)⁺/H, FAD, FMN, [2Fe-2S]
  and [4Fe-4S] clusters, Fe²⁺/Fe³⁺) and group carriers (ATP/ADP/AMP, CoA,
  acetyl-CoA, SAM/SAH, UDP/UTP). H⁺ and water are by far the most frequent,
  stripped from 3,080 and 1,744 reactions. Matched by molecular formula
  including charge, with the full list and per-species counts in
  `data/processed/cofactors_matched.tsv`.

## Split schemes

All five request a 20% test set, repeated over 5 seeds. Only the random split
delivers exactly that: group splits move whole groups, so the realised test
fraction ranges from 13.2% to 24.4% (mean 15.8% for the scaffold split, 20.4%
for reaction T=0.4). Per-split sizes are in `results/split_summary.tsv`.

1. **random** — stratified, the optimistic baseline.
2. **protein clustered** — MMseqs2 `easy-cluster` at 30% identity, 80% coverage;
   whole clusters move together (3,059 proteins → 1,784 clusters).
3. **scaffold clustered** — Bemis–Murcko scaffold of the primary substrate
   (largest component by heavy-atom count after cofactor stripping). Acyclic
   substrates, 29.3% of rows, are grouped by their own canonical SMILES rather
   than pooled into one bin holding 1,009 rows.
4. **reaction T=0.4 / T=0.6** — Butina clustering of the difference fingerprint
   by Tanimoto similarity. This is the chemistry analogue of scheme 2: scheme 2
   groups by sequence similarity and arm A reads sequence; this groups by
   transformation similarity and arm B reads the transformation.

Verified per split rather than assumed: no group straddles its split, every test
set contains all three classes, and feature rows align with group rows.

## Models and metric

`DummyClassifier(most_frequent)` as the floor, `LogisticRegression`, and
`RandomForestClassifier`. Scaling sits inside an sklearn `Pipeline` so it is fit
on training rows only. `class_weight="balanced"` by default, since macro-F1
weights classes equally and the training objective should match the metric.
No hyperparameter tuning. No deep learning, no embeddings, no GPU.

A **BLAST top-hit** baseline runs alongside, outside the sklearn grid because it
needs raw sequences rather than feature matrices. `makeblastdb` is built inside
each split from training rows only. It does not use `-max_target_seqs 1`, which
returns the first hit found rather than a guaranteed best one; 25 hits are kept
and the best bitscore chosen explicitly.

**Macro-F1** is the primary metric: F1 computed per class, then averaged with
equal weight, so failure on the 565-row EC 3 class costs as much as failure on
the 1,633-row EC 1 class. Accuracy would reward a model that ignored EC 3.

Split assignments are written to `data/processed/splits.tsv` so results are
reproducible without re-splitting.

## Limitations

- **Three classes, not seven.** EC 4–7 are excluded by design.
- **Arm B's score is near the ceiling partly by construction**, since EC class is
  largely defined by reaction type. Read it as "the reaction side of this task is
  nearly saturated," not "this model is excellent."
- **The scaffold split only controls the primary substrate's ring system.** Other
  components are uncontrolled under that scheme; the reaction-clustered schemes
  exist because of this.
- **30% identity is a convention.** Remote homologues below that threshold can
  still straddle the protein split, so arm A's 0.397 is still an optimistic
  estimate of performance on a truly novel family.
- **`GroupShuffleSplit` cannot stratify.** Test class mix drifts up to 3.9% under
  the scaffold split; per-split mixes are recorded in
  `results/split_summary.tsv`.
- **Reaction direction comes from Rhea's left-to-right ID**, which is not
  necessarily the physiological direction, so "substrate" and "product" are
  as-written rather than as-catalysed.
- **The cofactor list is hand-curated** (33 formulas). Two listed entries, FADH⁻
  and FMNH⁻, never matched any row.
- **One protein per reaction** means the protein arm sees 3,059 distinct
  sequences, fewer than the 145,205 available in the raw join.
- **Arm A is a weak representation, not a fair test of sequence-based ML.**
  Composition features discard residue order, and BLAST beats them on every
  split. Order-preserving features were out of scope; the comparison that
  matters for "can sequence predict EC class" is BLAST's, not arm A's.

## Reproducing

Requires Python 3.13, [MMseqs2](https://github.com/soedinglab/MMseqs2) and
BLAST+ (`brew install mmseqs2 blast` on macOS).

```bash
python3.13 -m venv .venv
.venv/bin/pip install -r requirements.txt
./run_all.sh
```

`rdkit` is pinned to 2025.09.6 deliberately: in 2026.09.3, `MurckoDecompose`
raises `RuntimeError: bad any cast` on every molecule, which breaks scaffold
splitting.

Each script also runs standalone and reads and writes files; `run_all.sh` just
orders them.

## Layout

```
src/fetch.py      download Rhea tables; batch-fetch UniProt sequences
src/clean.py      join, filter, choose one representative protein per reaction
src/features.py   build arms A, B, B'
src/cluster.py    protein / scaffold / transformation groupings
src/split.py      5 schemes x 5 seeds, assignments saved to disk
src/train.py      4 arms x 5 schemes x 5 seeds x 3 models = 300 fits
src/blast_baseline.py  nearest-neighbour baseline, train-only BLAST database
src/report.py     tables, macro-F1 figure, confusion matrices
results/          metrics.json, report.md, PNGs, per-split summary
data/             gitignored; rebuilt by run_all.sh
```
