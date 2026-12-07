# Project brief: Enzyme class prediction from reaction and sequence features

## Context
Independent CV project, ~3 days of long sessions, deadline-driven (Purdue SURF
application). Goal is to close a stated gap: "ML and cheminformatics would be new
learning areas." Not research, not a publication. The success criterion is that I
can explain every line and defend the evaluation in an interview.

I am a biotech undergrad, strong in Python/Colab, bioinformatics and FBA/pathway
work. New to scikit-learn and RDKit.

## Working style I want
- Stay in Plan or Manual mode. Do not auto-write large files I haven't read.
- Before each stage, tell me what you're about to do and why, briefly.
- When there's a design choice with real tradeoffs, ask me instead of picking.
- Explain unfamiliar sklearn/RDKit idioms in one line as they appear.
- Keep code compact and readable over clever.

## What we're building
A classifier predicting broad enzyme class (EC 1 oxidoreductase / 2 transferase /
3 hydrolase) from two feature modalities, and a benchmark of how performance
degrades under realistic train/test splits.

The deliverable is NOT the classifier. It is a table of 3 feature arms x 3 split
schemes, plus confusion matrices and written error analysis.

## Data
Primary source: Rhea (reaction database, free, no auth) joined to UniProt.
  ftp.expasy.org/databases/rhea/tsv/
    rhea2ec.tsv              - Rhea ID -> EC number
    rhea-reaction-smiles.tsv - Rhea ID -> reaction SMILES
    rhea2uniprot_sprot.tsv   - Rhea ID -> reviewed UniProt accession
Sequences: UniProt REST (rest.uniprot.org), TSV, fields=accession,sequence.

IMPORTANT: I am not certain of the exact column names/headers in those Rhea
files. Download and inspect them first; do not assume a schema. Write the loader
defensively and show me the real head() output before building on it.

## Dataset construction
One row = (uniprot_accession, rhea_id) pair, so every row has BOTH a protein
sequence and a reaction SMILES. This keeps the three feature arms comparable on
identical rows.

Known subtlety to handle explicitly: one reaction maps to many enzymes and one
enzyme to many reactions, so rows are not independent. Flag the duplication
level to me once you know it; we decide together how to handle it.

Cleaning: drop entries whose EC maps to more than one top-level class, drop
unparseable SMILES, drop fragments. Target roughly 2-5k rows across 3 classes.

## Features (3 arms)
A. Protein: amino-acid composition (20) + dipeptide composition (400) + length.
B. Reaction: RDKit Morgan fingerprints of substrates and products, plus a
   difference fingerprint (product FP - substrate FP). Basic descriptors (MW,
   logP, atom counts) optional.
C. Both: concatenated.

Explicitly exclude from features: protein names, EC strings, GO terms, any
annotation text. These leak the label.

## Splits (3 schemes)
1. Random stratified (the optimistic baseline everyone reports).
2. Protein-clustered: MMseqs2 easy-cluster at 30% identity, cluster = group,
   GroupShuffleSplit so no cluster straddles the split.
3. Scaffold-clustered: RDKit Murcko scaffold of the primary substrate as group.

MMseqs2 has no native Windows build — if that's a problem, flag it and we'll
decide between WSL, Colab, or a CD-HIT substitute.

Preprocessing (scaling) must be fit on train only. Use sklearn Pipeline.

## Models
DummyClassifier(most_frequent) as floor, LogisticRegression, RandomForest.
Optional if time: BLAST top-hit baseline (makeblastdb on train only).
No deep learning, no ESM embeddings, no GPU. Out of scope deliberately.

## Metrics
Macro-F1 primary. Per-class precision/recall. Confusion matrix per split scheme.
Fixed random seed. Save split assignments to disk so results are reproducible.

## Repo layout
  README.md, requirements.txt, .gitignore, run_all.sh
  src/  fetch.py clean.py features.py cluster.py split.py train.py report.py
  data/ (gitignored)
  results/ metrics.json + confusion matrix PNGs

Each script runnable standalone, reading and writing files. No giant notebook.

## Decisions that are mine, not yours — ask me
- Final choice of EC classes if the data is badly imbalanced
- How to handle the enzyme/reaction duplication above
- Identity threshold for clustering if 30% proves too aggressive
- What counts as "the primary substrate" for scaffold splitting
- Interpretation of the results

## Non-goals
Do not expand to all 7 EC classes. Do not add deep models. Do not build a web UI
or API. Do not tune hyperparameters extensively. Do not overclaim in the README:
this predicts 3 broad classes, it does not predict enzyme function or substrate.

## Expected finding
Learned models should perform well on the random split and degrade on the
clustered splits. That degradation is the result, not a failure. If the random
split looks near-perfect, suspect leakage before celebrating — check this on day
one, not at write-up.

## Start here
Download the Rhea files, inspect the actual schemas, and show me what's there.
Don't write the pipeline until we've both seen the real data.