# Error analysis

Which enzymes each approach gets wrong, and why. Headline macro-F1 figures hide
the fact that the same score can mean very different failure modes.

All per-row analysis below uses **seed 0** (the saved predictions), so counts
are from a single split. Aggregate scores quoted for context are means over 5
seeds. Regenerate the inputs with:

```bash
.venv/bin/python src/train.py                 # -> results/predictions.tsv
.venv/bin/python src/blast_baseline.py --schemes protein reaction40 --seeds 1
```

## 1. Arm A does not degrade, it abandons a class

Under protein clustering arm A scores 0.397 macro-F1 — but the per-subclass
breakdown shows that is not a uniform decline. Error rate by EC subclass
(subclasses with at least 12 test rows):

| EC subclass | what it does | n | errors | error rate |
|---|---|---|---|---|
| 3.6 | acting on acid anhydrides (ATPases, GTPases) | 13 | 13 | **100%** |
| 3.5 | acting on C–N bonds other than peptide | 34 | 32 | 94% |
| 3.1 | ester hydrolases | 26 | 23 | 88% |
| 2.7 | transferring phosphorus-containing groups (kinases, nucleotidyltransferases) | 49 | 26 | 53% |
| 2.4 | glycosyltransferases | 43 | 22 | 51% |
| 2.5 | transferring alkyl/aryl groups | 37 | 16 | 43% |
| 2.1 | transferring one-carbon groups | 48 | 19 | 40% |
| 1.3 | acting on the CH–CH group of donors | 33 | 13 | 39% |

**Every hydrolase subclass is at or near total failure.** EC 3 recall is 5%
overall. The dominant error directions are `1.14 → EC 2` (32 rows),
`1.1 → EC 2` (26), `2.7 → EC 1` (25), `3.5 → EC 1` (22), `2.4 → EC 1` (22).

Read together, those say the model has largely collapsed onto predicting the two
majority classes. Macro-F1 of 0.397 is therefore better described as *two
classes handled poorly and one not at all* than as *uniformly mediocre*. This is
exactly what macro-F1 is for — accuracy would have hidden it, since EC 3 is only
16% of rows.

## 2. Arm B's few errors are chemically coherent

Under the strictest split (transformation-clustered, Tanimoto 0.4) arm B makes
30 errors in 839 rows (3.6%). They are not scattered at random:

| EC subclass | n | errors | error rate |
|---|---|---|---|
| 2.5 transferring alkyl/aryl groups | 19 | 3 | 16% |
| 2.6 transferring nitrogenous groups | 16 | 2 | 13% |
| 1.3 acting on the CH–CH group of donors | 33 | 3 | 9% |
| 1.14 acting on paired donors, incorporating or reducing O₂ | 116 | 9 | 8% |

The single largest error direction is **`1.14 → EC 2`, 9 of the 30 errors**, and
those 9 turn out to be one coherent group.

**All nine are EC 1.14.19 — acyl-CoA and acyl-lipid desaturases.** They are not
oxygen-inserting enzymes: a desaturase removes two hydrogens to form a C=C
double bond and reduces O₂ to two molecules of water. Of the 15 EC 1.14.19
rows in this test set, 9 are misclassified, an error rate of 60% against arm B's
overall 3.6%.

Two measured facts explain it:

- **All nine substrates carry a coenzyme A thioester.** A CoA-like group appears
  in 16.0% of EC 2 reactions but only 5.3% of EC 1 ones, so its presence points
  three times more strongly to transferase than to oxidoreductase.
- **The actual chemistry is minimal.** These nine have a median of 17 changed
  fingerprint bits, against 31 for arm B's correct predictions. Removing two
  hydrogens from a long fatty acyl chain barely alters the molecule.

*Interpretation:* the model is shown a large molecule whose most conspicuous
feature is a transferase-associated carrier group, plus a very small change
buried in a C18 chain. It weighs the carrier over the chemistry. That is a real
limitation of a whole-molecule fingerprint — the informative part of the
reaction is a tiny fraction of what the fingerprint encodes.

The remaining error directions are each 1–3 rows (`1.3 → EC 2`, `2.5 → EC 1`,
`1.21 → EC 2`, `2.6 → EC 1`, `3.1 → EC 2`, and a long tail of singletons). Those
counts are too small to support any mechanism, and no story is offered for them.

Across all 30 errors the same pattern holds: median 20 changed bits against 31
for correct predictions. Arm B fails where there is least chemical evidence to
read.

## 3. BLAST's weakness is coverage, not accuracy

This is the most actionable finding, and it is invisible in the macro-F1 column.
BLAST accuracy, split by the identity of the top hit (protein-clustered split):

| top-hit identity | n | accuracy |
|---|---|---|
| >60% | 4 | 100% |
| 40–60% | 22 | 86% |
| 30–40% | 136 | 93% |
| 25–30% | 244 | 95% |
| <25% | 73 | 92% |
| **no hit at all** | **151** | **33%** |

**When BLAST finds any hit, it is 86–100% accurate regardless of identity — even
below 25%.** When it finds nothing, it falls back to the majority class and
scores at chance. Its overall 0.750 is therefore a blend of near-perfect
performance on three quarters of queries and no information on the rest.

The same pattern holds on the transformation-clustered split, more sharply: with
a hit, 89–99%; without one (275 of 839 queries), 24%.

So the way to improve the sequence baseline is **not** a better classifier — it
is more sensitive search (profile methods such as PSI-BLAST or HMMER, which
detect homology BLAST misses). That is a different project, but it is the
honest next step, and it is worth noticing that remote hits at 25–30% identity
were just as informative as close ones.

## 4. The modalities are not complementary here

Whether combining features helps depends on whether they fail on the same rows.
Protein-clustered split, 630 test rows:

| | share of rows |
|---|---|
| arm A and arm B both right | 54.0% |
| only arm B right | 41.4% |
| **only arm A right** | **2.2%** |
| neither right | 2.4% |

Arm A is almost entirely redundant: it rescues 2.2% of rows that arm B misses.
That is why arm C (both feature sets concatenated) is never better than arm B
alone — 0.950 against 0.963 under protein clustering. The extra 421 columns add
dilution, not signal.

Comparing against the *strong* sequence method instead changes the picture only
slightly. On the transformation-clustered split, BLAST rescues 2.3% of rows arm
B misses, and 1.3% defeat both. But where arm B is wrong (30 rows), BLAST is
right on 63% of them — so there is genuine complementarity on the hard cases,
just not enough of them to move a macro-average.

## 5. The irreducible floor

Across both splits, **1.3–2.4% of test rows are missed by every approach
tried**. Some of this is presumably genuine ambiguity: 19 of 1,784 protein
clusters contain enzymes from more than one EC class — sequences similar enough
to cluster together, most likely homologues that have diverged in function,
which no sequence-only method can separate. Similarly, 225 of 1,132 scaffold
groups span multiple classes.

That suggests a rough ceiling near 98% accuracy for the methods tried here
(another method might recover some of these rows) — which arm B (96.4% on the hardest split) is already close to.

## 6. What this changes about the conclusions

- **Arm A's poor score is a representation problem, not a difficulty result.**
  BLAST reaches 0.750 on the same split with the same information, so EC class
  *is* recoverable from sequence; composition features just throw away what
  matters. Any claim that "sequence does not generalise across homology" would
  be wrong.
- **Arm B's high score survives scrutiny.** Its errors concentrate in subclasses
  that are chemically ambiguous under a difference fingerprint, and on reactions
  with the least chemical evidence. That is what a model reading real signal
  looks like when it fails, as opposed to one exploiting a leak.
- **Concatenating feature sets is not a free win.** It helped nowhere here, and
  the overlap analysis explains why in advance — worth checking before assuming
  more features are better.
