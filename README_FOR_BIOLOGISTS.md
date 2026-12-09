# The same project, explained without the machine learning

This is a plain-language version of [README.md](README.md). No ML background
assumed. If a term appears, it gets explained the first time.

## The question

Given an enzyme, can a computer work out whether it is an **oxidoreductase**
(EC 1), a **transferase** (EC 2) or a **hydrolase** (EC 3)?

That part is ordinary. The real question is the one underneath it:

> When someone reports that their computer method "works", how much of that is
> real, and how much is an artefact of how they tested it?

That is what this project measures. The classifier is just the instrument.

## Why testing is the hard part

A model is trained on some enzymes and then tested on others, to see whether it
has learned anything. The catch is **which** enzymes you hold back for testing.

Suppose you shuffle everything and take 20% at random. Your test set will be
full of enzymes whose close relatives are sitting in the training set. The model
sees a test enzyme, recognises something that looks almost identical, and copies
that answer. It scores brilliantly — and you have learned nothing about whether
it works on something genuinely new.

This is called **data leakage**: information about the answer reaching the model
by a route that will not exist in real use. It is the single most common reason
published computational biology results do not reproduce.

The fix is to split the data so that **whole families stay together**. If one
member of a protein family is in the test set, all of them are. Then the model
has to handle a family it has truly never seen.

This project measures the gap between those two ways of testing.

## The data

**3,438 enzyme reactions**, each with two things attached:

- the **protein sequence** of the enzyme (the string of amino acids), and
- the **chemical reaction** it catalyses, written as structures.

Built from Rhea (a reaction database) joined to UniProt (a protein database).
Only reviewed, manually curated entries. Split roughly 1,633 / 1,240 / 565
across the three EC classes.

Each row is one reaction, so every method is compared on exactly the same
enzymes.

## The three approaches

**1. Protein tally.** Count the amino acids in the sequence — how many
alanines, how many cysteines — plus how many of each neighbouring pair, plus the
length. 421 numbers per enzyme.

Think of describing a recipe purely by weighing the ingredients. "500 g flour,
3 eggs, 200 g sugar" is real information, but it will not tell you whether the
result is a cake or pancakes. The *order of operations* does that, and the tally
throws it away.

**2. Reaction before-and-after.** Describe the chemical structures on each side
of the reaction, then record what changed — which chemical groups were created
and which were destroyed. This is the part of the reaction that is the
enzyme's actual job.

**3. BLAST.** No machine learning at all. BLAST is the standard sequence-search
tool: it aligns a query against a database and returns the closest matches. The
baseline here simply takes the best match and assigns the query that enzyme's
EC class — the "copying" is ours, not BLAST's. Included deliberately, to ask
whether the fancy approach beats the obvious one.

## Reading the scores

Everything is scored with **macro-F1**, a number from 0 to 1.

- **About 0.22** is what you get by always guessing the commonest class (it
  varies a little with the split, 0.16 to 0.26). This is the floor. Anything
  near it has learned nothing.
- **1.0** is perfect.

"Macro" means the three EC classes count equally, even though hydrolases are
only a sixth of the data. That is deliberate: a model that ignored hydrolases
entirely would still look decent on plain accuracy, and macro-F1 refuses to
reward that.

## What happened

Each column is a harder, more honest test than the one before it.

| approach | easy test (random) | hard test (relatives kept out) |
|---|---|---|
| protein tally | 0.59 | **0.40** |
| reaction before-and-after | 0.98 | **0.97** |
| BLAST | 0.85 | **0.75** |

"Relatives kept out" means the appropriate kind of relative for each method:
for the two sequence-based approaches, related **proteins** are kept out of the
test set; for the reaction method, chemically **similar reactions** are. Testing
a reaction method against unseen protein families would not be a hard test of
it, and vice versa. The full five-scheme table is in
[README.md](README.md).

Three things to take from this.

### The protein tally was mostly cheating

It dropped from 0.59 to 0.40 — close to the 0.22 floor — once relatives were
kept out of the test set. So most of what looked like skill was family
recognition.

And it failed unevenly. It essentially **stopped predicting "hydrolase"
altogether**, getting only 5% of them right and calling most of them
oxidoreductases instead.

There is a biological reason. "Hydrolase" means *cuts a bond using water*, and
very different proteins do that — proteases, lipases, nucleases, phosphatases.
They share a chemical job rather than a common origin. In this dataset the 565
hydrolases are spread across 381 different families, the largest containing just
12 enzymes. Oxidoreductases are more concentrated: their largest family holds
94, and many share recognisable cofactor-binding machinery — 69% of the EC 1
reactions here use NAD(P), FAD or FMN. There is simply no common "tally" for hydrolase
to find.

(Families here are the groups produced by clustering at 30% sequence identity,
so "different families" means no detectable close relationship — not a proven
absence of shared ancestry.)

### The reaction description held up

It barely moved: 0.98 → 0.97, even under the strictest test we could build.

How strict is worth spelling out. Under the easy random test, **41% of test
reactions had an exactly matching transformation sitting in the training set** —
the model had quite literally seen that chemistry before. Under the strict test,
none did. The score was the same either way.

But this is **less impressive than it sounds**, and the honest reading matters
here. EC class is largely *defined* by reaction type. A hydrolase splits a bond
using water; a transferase moves a group from one molecule to another. If your
method looks directly at what the reaction did, you are reading something very
close to the definition of the answer.

So the right conclusion is not "this model is excellent". It is **"this task is
nearly trivial from the reaction side"** — which is itself worth knowing, and
stops anyone overselling the result.

Where it does fail is revealing. Its single commonest mistake — 9 of only 30
errors — is calling **fatty-acid desaturases** (EC 1.14.19) transferases. Those
enzymes remove two hydrogens from a fatty acyl chain to create a double bond,
reducing O₂ to water in the process.

Two things trip it up, and both are measurable. Every one of those substrates
carries a **coenzyme A** group, which appears in 16% of transferase reactions
but only 5% of oxidoreductase ones — so CoA is a strong hint towards
"transferase". Meanwhile the real chemical change, losing two hydrogens from a
long chain, is tiny: these reactions change about half as much of the molecule
as the ones the model gets right.

So it sees a big molecule wearing a transferase's badge, and a change almost too
small to notice. That is an honest failure — the informative part of the
reaction is a very small fraction of what the method looks at.

### BLAST beat the machine learning

0.75 against the protein tally's 0.40, on identical data.

Worth sitting with, because it is the most useful result here. BLAST aligns
sequences position by position, so it uses the *order* the tally discarded.

Its behaviour splits cleanly in two:

- When BLAST finds **any** similar sequence, it is right **86–100%** of the
  time — even when the match is below 25% identity.
- When it finds **nothing** (about a quarter of cases), it has nothing to copy
  and guesses, scoring about 33%.

So BLAST's weakness is not accuracy, it is **coverage**. The way to improve it
is a more sensitive search — profile-based methods such as PSI-BLAST or HMMER,
which detect distant relationships BLAST misses — not a cleverer classifier.

## What the project actually shows

The scores above are measurements, and anyone can reproduce them. The three
points below are **arguments about what they mean** — well supported, but
arguments, and a reader is entitled to disagree with them.

1. **How you split your data can matter more than which model you use.** The
   same protein method scores 0.59 or 0.40 depending only on how the test set
   was chosen. Only one of those numbers describes real-world performance.
2. **How you describe your data matters just as much.** The protein tally lost
   to a 30-year-old alignment tool, because it threw away sequence order. That
   is a limitation of the description, not a fact about enzymes.
3. **A high score deserves suspicion before celebration.** The reaction method's
   0.97 is real, but it reflects the task being close to definitional rather
   than the model being clever.

## What this is not

It predicts three broad classes. It does **not** predict enzyme function, EC
subclass, or which substrate an enzyme prefers. It covers EC 1–3 only, not all
seven classes. And the protein tally is a deliberately simple description —
a fair test of sequence-based machine learning would need methods that preserve
residue order, which were out of scope here.

## If you want more detail

- [README.md](README.md) — the technical version, with methods and limitations
- [ERROR_ANALYSIS.md](ERROR_ANALYSIS.md) — which enzymes fail and why
- [results/report.md](results/report.md) — full tables
