"""Build the two feature arms from data/processed/dataset.tsv.

    python src/features.py            # -> data/processed/features.npz

Arm A (protein, 421 cols): amino-acid composition (20) + dipeptide composition
    (400) + sequence length. Compositions are fractions, so they are comparable
    across proteins of different length; length is kept raw as its own column.

Arm B (reaction, 3 x bits cols): count-based Morgan fingerprints of the
    substrate side, the product side, and the difference (product - substrate).
    Counts rather than bits, because a difference of binary bits collapses to
    {-1, 0, 1} and loses how many copies of a substructure changed.

Arm C (both) is NOT stored: train.py concatenates A and B, so the two cannot
drift out of sync with each other.

No scaling happens here. Scaling must be fit on the training split only, so it
lives in the sklearn Pipeline in train.py.

Deliberately excluded, because they leak the label: protein names, EC strings,
GO terms, any annotation text. The only inputs are the sequence and the SMILES.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

AA = "ACDEFGHIKLMNPQRSTVWY"
AA_INDEX = {a: i for i, a in enumerate(AA)}
DIPEPTIDES = [a + b for a in AA for b in AA]
DIPEPTIDE_INDEX = {d: i for i, d in enumerate(DIPEPTIDES)}


def protein_features(seq: str) -> np.ndarray:
    """20 AA fractions + 400 dipeptide fractions + length."""
    x = np.zeros(len(AA) + len(DIPEPTIDES) + 1, dtype=np.float32)

    for residue in seq:
        x[AA_INDEX[residue]] += 1.0
    x[: len(AA)] /= len(seq)

    offset = len(AA)
    # Overlapping pairs: 'MKT' -> 'MK', 'KT'. n-1 dipeptides in an n-mer.
    for i in range(len(seq) - 1):
        x[offset + DIPEPTIDE_INDEX[seq[i : i + 2]]] += 1.0
    n_pairs = max(len(seq) - 1, 1)
    x[offset : offset + len(DIPEPTIDES)] /= n_pairs

    x[-1] = len(seq)
    return x


def protein_feature_names() -> list[str]:
    return [f"aa_{a}" for a in AA] + [f"dp_{d}" for d in DIPEPTIDES] + ["seq_length"]


def side_fingerprint(side_smiles: str, gen) -> np.ndarray:
    """Count fingerprint of one side of a reaction.

    A side like 'A.B' parses as a single Mol with several disconnected
    components, so one fingerprint covers the whole side.
    """
    mol = Chem.MolFromSmiles(side_smiles)
    if mol is None:  # clean.py already rejected unparseable reactions
        raise ValueError(f"unparseable side: {side_smiles[:60]}")
    return gen.GetCountFingerprintAsNumPy(mol).astype(np.float32)


def reaction_features(substrate: str, product: str, gen) -> np.ndarray:
    sub = side_fingerprint(substrate, gen)
    prod = side_fingerprint(product, gen)
    # The difference is what the reaction actually does: substructures created
    # are positive, substructures consumed are negative.
    return np.concatenate([sub, prod, prod - sub])


def reaction_feature_names(bits: int) -> list[str]:
    return (
        [f"sub_{i}" for i in range(bits)]
        + [f"prod_{i}" for i in range(bits)]
        + [f"diff_{i}" for i in range(bits)]
    )


def descriptor_features(substrate: str, product: str) -> np.ndarray:
    """Optional coarse chemistry: MW, logP, heavy-atom count, and deltas."""
    out = []
    mols = []
    for side in (substrate, product):
        mol = Chem.MolFromSmiles(side)
        mols.append(mol)
        out += [
            Descriptors.MolWt(mol),
            Descriptors.MolLogP(mol),
            float(mol.GetNumHeavyAtoms()),
        ]
    sub, prod = out[:3], out[3:]
    out += [p - s for s, p in zip(sub, prod)]
    return np.array(out, dtype=np.float32)


DESCRIPTOR_NAMES = [
    "sub_mw", "sub_logp", "sub_heavy",
    "prod_mw", "prod_logp", "prod_heavy",
    "d_mw", "d_logp", "d_heavy",
]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dataset", type=Path, default=Path("data/processed/dataset.tsv"))
    p.add_argument("--out", type=Path, default=Path("data/processed/features.npz"))
    p.add_argument("--bits", type=int, default=1024, help="Morgan fingerprint size")
    p.add_argument("--radius", type=int, default=2, help="Morgan radius")
    p.add_argument("--descriptors", action="store_true",
                   help="append MW/logP/heavy-atom descriptors to arm B")
    a = p.parse_args()

    df = pd.read_csv(a.dataset, sep="\t", dtype=str)
    print(f"{len(df)} rows from {a.dataset}")

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=a.radius, fpSize=a.bits)

    X_protein = np.vstack([protein_features(s) for s in df["sequence"]])
    X_reaction = np.vstack([
        reaction_features(s, p_, gen)
        for s, p_ in zip(df["substrate_smiles"], df["product_smiles"])
    ])
    reaction_names = reaction_feature_names(a.bits)

    if a.descriptors:
        X_desc = np.vstack([
            descriptor_features(s, p_)
            for s, p_ in zip(df["substrate_smiles"], df["product_smiles"])
        ])
        X_reaction = np.hstack([X_reaction, X_desc])
        reaction_names = reaction_names + DESCRIPTOR_NAMES

    y = df["ec_class"].to_numpy(dtype=str)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        a.out,
        X_protein=X_protein,
        X_reaction=X_reaction,
        y=y,
        protein_names=np.array(protein_feature_names(), dtype=object),
        reaction_names=np.array(reaction_names, dtype=object),
        # Row keys, so cluster.py and split.py can align groups to these rows.
        master_id=df["MASTER_ID"].to_numpy(dtype=str),
        accession=df["accession"].to_numpy(dtype=str),
    )

    print(f"arm A protein : {X_protein.shape}")
    print(f"arm B reaction: {X_reaction.shape}")
    print(f"arm C both    : ({len(df)}, {X_protein.shape[1] + X_reaction.shape[1]}) "
          f"(built in train.py)")
    print(f"class balance : {pd.Series(y).value_counts().sort_index().to_dict()}")
    for name, X in [("A", X_protein), ("B", X_reaction)]:
        nz = (X != 0).sum(axis=1)
        print(f"arm {name} nonzero per row: median {int(np.median(nz))} "
              f"of {X.shape[1]} ({np.median(nz) / X.shape[1]:.1%})")
    print(f"\nwrote   {a.out} "
          f"({a.out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
