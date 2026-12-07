"""Build the modelling table from the raw Rhea tables and UniProt sequences.

Runs in two stages, either side of `fetch.py sequences`:

    python src/clean.py candidates     # -> data/interim/{reactions.tsv,accessions.txt}
    python src/fetch.py sequences
    python src/clean.py finalize       # -> data/processed/dataset.tsv

Why two stages: we cannot know which accessions to download until the Rhea join
is done, and we cannot pick one representative protein per reaction until we
know which sequences are actually usable. So stage one emits a small pool of
candidate proteins per reaction, and stage two picks a representative from the
candidates whose sequence came back clean.

One row of the final table = one reaction, carrying both a reaction SMILES and a
protein sequence, so the three feature arms are compared on identical rows.

Filters, in order (see the funnel printed by each stage):
  - drop reactions whose EC maps to >1 top-level class
  - keep only EC top-level classes 1, 2, 3
  - require a reaction SMILES (found at master+1; see fetch.py schema note)
  - drop SMILES containing '*' (generic R-groups / polymer stubs: their Morgan
    fingerprints and Murcko scaffolds are not chemically meaningful)
  - drop SMILES that RDKit cannot parse
  - require at least one reviewed UniProt protein with a usable sequence
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

# RDKit prints a warning per unparseable molecule; we count them ourselves.
RDLogger.DisableLog("rdApp.*")

CLASSES = ("1", "2", "3")
SEED = 0
# The 20 standard amino acids. Sequences containing anything else (X, B, Z, U, O
# for unknown / ambiguous / selenocysteine / pyrrolysine) are dropped, because
# amino-acid and dipeptide composition are defined over these 20.
STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")
MIN_LENGTH = 50


class Funnel:
    """Prints how many rows survive each filter, so the losses are visible."""

    def __init__(self, label: str) -> None:
        print(f"\n=== {label}")

    def step(self, n: int, label: str) -> None:
        print(f"{n:>7}  {label}")


def _valid_smiles(reaction_smiles: str) -> bool:
    """A reaction SMILES is 'A.B>>C.D'. Every component must parse."""
    if reaction_smiles.count(">>") != 1:
        return False
    for side in reaction_smiles.split(">>"):
        if not side:
            return False
        for part in side.split("."):
            # MolFromSmiles returns None rather than raising on bad input.
            if not part or Chem.MolFromSmiles(part) is None:
                return False
    return True


def stage_candidates(raw: Path, interim: Path, pool: int) -> None:
    f = Funnel("stage 1: Rhea join and reaction-level filters")

    ec = pd.read_csv(raw / "rhea2ec.tsv", sep="\t", dtype=str)
    ec["ec_class"] = ec["ID"].str.split(".").str[0]
    f.step(ec["MASTER_ID"].nunique(), "master reactions with an EC")

    n_classes = ec.groupby("MASTER_ID")["ec_class"].nunique()
    ec = ec[ec["MASTER_ID"].isin(n_classes[n_classes == 1].index)]
    f.step(ec["MASTER_ID"].nunique(), "after dropping multi-class EC")

    ec = ec[ec["ec_class"].isin(CLASSES)].drop_duplicates("MASTER_ID")
    ec = ec[["MASTER_ID", "ID", "ec_class"]].rename(columns={"ID": "ec"})
    f.step(len(ec), f"restricted to EC {'/'.join(CLASSES)}")

    # SMILES are keyed by directional id; EC by master id. Join via master+1.
    smiles = pd.read_csv(
        raw / "rhea-reaction-smiles.tsv",
        sep="\t",
        header=None,  # this file genuinely has no header row
        names=["lr_id", "reaction_smiles"],
        dtype={"lr_id": int, "reaction_smiles": str},
    )
    ec["lr_id"] = ec["MASTER_ID"].astype(int) + 1
    df = ec.merge(smiles, on="lr_id", how="inner")
    f.step(len(df), "with a reaction SMILES at master+1")

    df = df[~df["reaction_smiles"].str.contains(r"\*", regex=True)]
    f.step(len(df), "after dropping '*' (generic/polymer) SMILES")

    df = df[df["reaction_smiles"].map(_valid_smiles)]
    f.step(len(df), "after dropping RDKit-unparseable SMILES")

    sides = df["reaction_smiles"].str.split(">>", expand=True)
    df["substrate_smiles"], df["product_smiles"] = sides[0], sides[1]

    # Reviewed UniProt proteins per reaction, keyed by master id.
    prot = pd.read_csv(
        raw / "rhea2uniprot_sprot.tsv", sep="\t", dtype=str, usecols=["MASTER_ID", "ID"]
    ).rename(columns={"ID": "accession"})
    prot = prot.drop_duplicates()
    df = df.merge(prot, on="MASTER_ID", how="inner")
    f.step(df["MASTER_ID"].nunique(), "reactions with >=1 reviewed protein")

    # Keep a seeded random pool of candidates per reaction, so dropping a
    # fragment in stage 2 costs a protein rather than a whole reaction.
    rng = np.random.default_rng(SEED)
    df = df.sort_values(["MASTER_ID", "accession"])  # deterministic starting order
    df["_r"] = rng.random(len(df))
    df["cand_rank"] = df.groupby("MASTER_ID")["_r"].rank(method="first").astype(int)
    df = df[df["cand_rank"] <= pool].drop(columns="_r")
    print(
        f"{len(df):>7}  (reaction, candidate protein) rows, "
        f"<={pool} per reaction, {df['accession'].nunique()} distinct accessions"
    )

    interim.mkdir(parents=True, exist_ok=True)
    cols = [
        "MASTER_ID", "lr_id", "ec", "ec_class",
        "reaction_smiles", "substrate_smiles", "product_smiles",
        "accession", "cand_rank",
    ]
    df[cols].to_csv(interim / "reactions.tsv", sep="\t", index=False)
    (interim / "accessions.txt").write_text(
        "\n".join(sorted(df["accession"].unique())) + "\n"
    )
    print(f"wrote   {interim / 'reactions.tsv'}")
    print(f"wrote   {interim / 'accessions.txt'}")


def stage_finalize(
    interim: Path, seq_file: Path, processed: Path, drop_fragments: bool
) -> None:
    f = Funnel("stage 2: sequence filters and representative choice")

    df = pd.read_csv(interim / "reactions.tsv", sep="\t", dtype=str)
    f.step(df["MASTER_ID"].nunique(), "reactions carried in from stage 1")

    # UniProt returns display names ('Entry', 'Sequence'), not the field codes
    # we asked for ('accession', 'sequence'), so rename explicitly.
    seqs = pd.read_csv(seq_file, sep="\t", dtype=str).rename(
        columns={
            "Entry": "accession",
            "Sequence": "sequence",
            "Length": "length",
            "Fragment": "fragment",
        }
    )
    seqs["is_fragment"] = seqs["fragment"].notna()
    print(f"{len(seqs):>7}  sequences fetched "
          f"({int(seqs['is_fragment'].sum())} flagged as fragments)")

    df = df.merge(seqs[["accession", "sequence", "is_fragment"]], on="accession")
    f.step(len(df), "candidate rows with a sequence")

    df = df[df["sequence"].notna()]
    nonstd = ~df["sequence"].map(lambda s: set(s) <= STANDARD_AA)
    short = df["sequence"].str.len() < MIN_LENGTH
    print(f"{int(nonstd.sum()):>7}  candidates dropped: non-standard residues")
    print(f"{int(short.sum()):>7}  candidates dropped: shorter than {MIN_LENGTH} aa")
    df = df[~nonstd & ~short]

    if drop_fragments:
        n = int(df["is_fragment"].sum())
        df = df[~df["is_fragment"]]
        print(f"{n:>7}  candidates dropped: UniProt fragment flag")
    f.step(len(df), "usable candidate rows")

    # Representative = lowest-ranked surviving candidate. Rank was assigned with
    # a fixed seed in stage 1, so this is reproducible and independent of which
    # candidates happened to fail.
    df["cand_rank"] = df["cand_rank"].astype(int)
    out = df.sort_values(["MASTER_ID", "cand_rank"]).drop_duplicates("MASTER_ID")
    f.step(len(out), "FINAL rows (one per reaction)")

    print("\nclass balance:", out["ec_class"].value_counts().sort_index().to_dict())
    print("distinct accessions:", out["accession"].nunique(), "of", len(out), "rows")
    print("fragments kept:", int(out["is_fragment"].sum()))
    print("sequence length: median",
          int(out["sequence"].str.len().median()),
          "| max", int(out["sequence"].str.len().max()))

    processed.mkdir(parents=True, exist_ok=True)
    dest = processed / "dataset.tsv"
    out.drop(columns="cand_rank").to_csv(dest, sep="\t", index=False)
    print(f"\nwrote   {dest}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="stage", required=True)

    pc = sub.add_parser("candidates", help="Rhea join; emit accessions to fetch")
    pc.add_argument("--raw", type=Path, default=Path("data/raw"))
    pc.add_argument("--interim", type=Path, default=Path("data/interim"))
    pc.add_argument("--pool", type=int, default=5,
                    help="max candidate proteins per reaction (default 5)")

    pf = sub.add_parser("finalize", help="attach sequences; pick representatives")
    pf.add_argument("--interim", type=Path, default=Path("data/interim"))
    pf.add_argument("--sequences", type=Path, default=Path("data/raw/sequences.tsv"))
    pf.add_argument("--processed", type=Path, default=Path("data/processed"))
    pf.add_argument("--drop-fragments", action="store_true",
                    help="drop UniProt entries flagged as incomplete")

    a = p.parse_args()
    if a.stage == "candidates":
        stage_candidates(a.raw, a.interim, a.pool)
    else:
        stage_finalize(a.interim, a.sequences, a.processed, a.drop_fragments)


if __name__ == "__main__":
    main()
