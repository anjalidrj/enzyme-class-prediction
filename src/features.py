"""Build the two feature arms from data/processed/dataset.tsv.

    python src/features.py            # -> data/processed/features.npz

Arm A (protein, 421 cols): amino-acid composition (20) + dipeptide composition
    (400) + sequence length. Compositions are fractions, so they are comparable
    across proteins of different length; length is kept raw as its own column.

Arm B (reaction, 3 x bits cols): count-based Morgan fingerprints of the
    substrate side, the product side, and the difference (product - substrate).
    Counts rather than bits, because a difference of binary bits collapses to
    {-1, 0, 1} and loses how many copies of a substructure changed.

Arm B' (reaction, cofactor-stripped): the same fingerprints computed after
    removing ubiquitous small molecules, redox cofactors and group carriers.
    EC classes are partly defined by these: NAD(P)H implies EC 1, consumed water
    implies EC 3, ATP/CoA/SAM imply EC 2. So a fingerprint of the raw reaction
    can read the label off the cofactor list instead of learning enzymology.
    Arm B' measures how much of arm B's performance is that shortcut.

Arm C (both) is NOT stored: train.py concatenates A and B, so the two cannot
drift out of sync with each other.

No scaling happens here. Scaling must be fit on the training split only, so it
lives in the sklearn Pipeline in train.py.

Deliberately excluded, because they leak the label: protein names, EC strings,
GO terms, any annotation text. The only inputs are the sequence and the SMILES.
"""

from __future__ import annotations

import argparse
import collections
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

# Components stripped for arm B', keyed by RDKit molecular formula (charge
# included). Matching on formula rather than on a typed-out SMILES string avoids
# transcription errors in molecules this large, and catches the protonation
# variants Rhea distinguishes. Every match is written to an audit TSV so the
# list can be checked against the data rather than taken on trust.
#   tier 1 ubiquitous small molecules  -> mostly the EC 3 (hydrolase) shortcut
#   tier 2 redox cofactors             -> the EC 1 (oxidoreductase) shortcut
#   tier 3 group carriers              -> the EC 2 (transferase) shortcut
COFACTOR_FORMULAS: dict[str, tuple[int, str]] = {
    # tier 1
    "H+": (1, "proton"),
    "H2O": (1, "water"),
    "O2": (1, "dioxygen"),
    "CO2": (1, "carbon dioxide"),
    "HO4P-2": (1, "phosphate"),
    "HO7P2-3": (1, "diphosphate"),
    "H4N+": (1, "ammonium"),
    "H2O2": (1, "hydrogen peroxide"),
    # tier 2
    "C21H26N7O14P2-": (2, "NAD+"),
    "C21H27N7O14P2-2": (2, "NADH"),
    "C21H25N7O17P3-3": (2, "NADP+"),
    "C21H26N7O17P3-4": (2, "NADPH"),
    "C27H30N9O15P2-3": (2, "FAD"),
    "C27H31N9O15P2-2": (2, "FADH-"),
    "C27H33N9O15P2-2": (2, "FADH2"),
    "C17H18N4O9P-3": (2, "FMN"),
    "C17H21N4O9P-2": (2, "FMNH2"),
    "C17H19N4O9P-2": (2, "FMNH-"),
    "Fe2S2+2": (2, "[2Fe-2S] oxidised"),
    "Fe2S2+": (2, "[2Fe-2S] reduced"),
    "H4Fe4S4+2": (2, "[4Fe-4S] oxidised"),
    "H4Fe4S4+": (2, "[4Fe-4S] reduced"),
    "Fe+2": (2, "Fe(II)"),
    "Fe+3": (2, "Fe(III)"),
    # tier 3
    "C10H12N5O13P3-4": (3, "ATP"),
    "C10H12N5O10P2-3": (3, "ADP"),
    "C10H12N5O7P-2": (3, "AMP"),
    "C21H32N7O16P3S-4": (3, "coenzyme A"),
    "C23H34N7O17P3S-4": (3, "acetyl-CoA"),
    "C15H23N6O5S+": (3, "S-adenosyl-L-methionine"),
    "C14H20N6O5S": (3, "S-adenosyl-L-homocysteine"),
    "C9H11N2O12P2-3": (3, "UDP"),
    "C9H11N2O15P3-4": (3, "UTP"),
}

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


class CofactorStripper:
    """Removes cofactor components from a reaction side, matching on formula."""

    def __init__(self, max_tier: int) -> None:
        self.max_tier = max_tier
        self._formula: dict[str, str] = {}  # component SMILES -> formula, cached
        self.matched: collections.Counter[str] = collections.Counter()
        self.emptied = 0

    def formula_of(self, component: str) -> str:
        if component not in self._formula:
            mol = Chem.MolFromSmiles(component)
            self._formula[component] = (
                rdMolDescriptors.CalcMolFormula(mol) if mol is not None else ""
            )
        return self._formula[component]

    def is_cofactor(self, component: str) -> bool:
        hit = COFACTOR_FORMULAS.get(self.formula_of(component))
        return hit is not None and hit[0] <= self.max_tier

    def strip(self, side_smiles: str) -> str:
        """Returns the side with cofactor components removed, possibly empty."""
        kept = []
        for component in side_smiles.split("."):
            if self.is_cofactor(component):
                name = COFACTOR_FORMULAS[self.formula_of(component)][1]
                self.matched[name] += 1
            else:
                kept.append(component)
        if not kept:
            self.emptied += 1
        return ".".join(kept)

    def audit(self) -> pd.DataFrame:
        rows = [
            {"name": name, "formula": formula, "tier": tier,
             "occurrences": self.matched.get(name, 0)}
            for formula, (tier, name) in COFACTOR_FORMULAS.items()
            if tier <= self.max_tier
        ]
        return pd.DataFrame(rows).sort_values(
            ["tier", "occurrences"], ascending=[True, False]
        )


def side_fingerprint(side_smiles: str, gen, bits: int) -> np.ndarray:
    """Count fingerprint of one side of a reaction.

    A side like 'A.B' parses as a single Mol with several disconnected
    components, so one fingerprint covers the whole side. An empty side (every
    component was a stripped cofactor) gives an all-zero fingerprint.
    """
    if not side_smiles:
        return np.zeros(bits, dtype=np.float32)
    mol = Chem.MolFromSmiles(side_smiles)
    if mol is None:  # clean.py already rejected unparseable reactions
        raise ValueError(f"unparseable side: {side_smiles[:60]}")
    return gen.GetCountFingerprintAsNumPy(mol).astype(np.float32)


def reaction_features(substrate: str, product: str, gen, bits: int) -> np.ndarray:
    sub = side_fingerprint(substrate, gen, bits)
    prod = side_fingerprint(product, gen, bits)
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
    p.add_argument("--strip-tier", type=int, default=3, choices=[0, 1, 2, 3],
                   help="cofactor tiers to strip for arm B' (0 disables it)")
    a = p.parse_args()

    df = pd.read_csv(a.dataset, sep="\t", dtype=str)
    print(f"{len(df)} rows from {a.dataset}")

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=a.radius, fpSize=a.bits)

    X_protein = np.vstack([protein_features(s) for s in df["sequence"]])
    X_reaction = np.vstack([
        reaction_features(s, p_, gen, a.bits)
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

    # Arm B': same features, cofactors removed first.
    X_reaction_nocof = None
    if a.strip_tier > 0:
        stripper = CofactorStripper(a.strip_tier)
        stripped = [
            (stripper.strip(s), stripper.strip(p_))
            for s, p_ in zip(df["substrate_smiles"], df["product_smiles"])
        ]
        X_reaction_nocof = np.vstack([
            reaction_features(s, p_, gen, a.bits) for s, p_ in stripped
        ])
        if a.descriptors:
            # Descriptors need a parseable molecule, so skip emptied sides.
            X_desc_nocof = np.vstack([
                descriptor_features(s, p_) if s and p_ else np.zeros(
                    len(DESCRIPTOR_NAMES), dtype=np.float32)
                for s, p_ in stripped
            ])
            X_reaction_nocof = np.hstack([X_reaction_nocof, X_desc_nocof])

        audit = stripper.audit()
        audit_path = a.out.parent / "cofactors_matched.tsv"
        audit.to_csv(audit_path, sep="\t", index=False)
        print(f"\nstripped tiers 1..{a.strip_tier}: "
              f"{int(audit.occurrences.sum())} components removed, "
              f"{stripper.emptied} reaction sides left empty")
        print(audit[audit.occurrences > 0].to_string(index=False))
        unmatched = audit[audit.occurrences == 0]["name"].tolist()
        if unmatched:
            print(f"listed but never seen in the data: {unmatched}")
        print(f"wrote   {audit_path}")

    y = df["ec_class"].to_numpy(dtype=str)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    extra = {} if X_reaction_nocof is None else {
        "X_reaction_nocofactor": X_reaction_nocof
    }
    np.savez_compressed(
        a.out,
        X_protein=X_protein,
        X_reaction=X_reaction,
        y=y,
        **extra,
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
    arms = [("A ", X_protein), ("B ", X_reaction)]
    if X_reaction_nocof is not None:
        print(f"arm B' no-cofac: {X_reaction_nocof.shape}")
        arms.append(("B'", X_reaction_nocof))
    for name, X in arms:
        nz = (X != 0).sum(axis=1)
        print(f"arm {name} nonzero per row: median {int(np.median(nz))} "
              f"of {X.shape[1]} ({np.median(nz) / X.shape[1]:.1%})")
    print(f"\nwrote   {a.out} "
          f"({a.out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
