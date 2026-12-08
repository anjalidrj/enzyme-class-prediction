"""Assign each row a protein cluster and a substrate scaffold group.

    python src/cluster.py            # -> data/processed/groups.tsv

These are the group labels for split schemes 2 and 3. Scheme 1 (random
stratified) needs no groups. Nothing here touches the labels, and nothing here
looks at the test set: clustering is a property of the inputs alone, so running
it over all rows at once does not leak. The split itself happens in split.py.

Scheme 2, protein-clustered: MMseqs2 easy-cluster at 30% sequence identity.
    Proteins too similar to each other land in one cluster, so a near-duplicate
    of a training enzyme cannot sit in the test set.

Scheme 4, transformation-clustered: Butina clustering of the reaction's
    difference fingerprint (which substructures the reaction creates and
    destroys), by Tanimoto similarity. This is the analogue of scheme 2 for
    chemistry: scheme 2 groups by sequence similarity and the protein arm reads
    sequence, this groups by transformation similarity and the reaction arm
    reads the transformation. Scheme 3 only controls the substrate's ring
    system, so it does not stop a near-identical transformation on a different
    scaffold from straddling the split; this does.

Scheme 3, scaffold-clustered: Bemis-Murcko scaffold of the primary substrate.
    'Primary substrate' = the largest component by heavy-atom count after
    cofactor stripping, so NADH/CoA/ATP are not mistaken for the substrate.
    Acyclic substrates have an empty Murcko scaffold, so they are grouped by
    their own canonical SMILES instead of being pooled into one huge group.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

# Reuse the cofactor table and fingerprint code from features.py rather than
# restating them, so the definitions cannot drift between the two scripts.
from features import CofactorStripper, side_fingerprint

RDLogger.DisableLog("rdApp.*")


# --------------------------------------------------------------------------
# Scheme 2: protein clusters
# --------------------------------------------------------------------------

def write_fasta(df: pd.DataFrame, dest: Path) -> int:
    """One record per distinct accession."""
    seqs = df.drop_duplicates("accession")[["accession", "sequence"]]
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w") as fh:
        for acc, seq in zip(seqs["accession"], seqs["sequence"]):
            fh.write(f">{acc}\n{seq}\n")
    return len(seqs)


def mmseqs_cluster(
    fasta: Path, min_seq_id: float, coverage: float, sensitivity: float
) -> dict[str, str]:
    """Run MMseqs2 easy-cluster; return accession -> cluster representative."""
    exe = shutil.which("mmseqs")
    if exe is None:
        sys.exit(
            "mmseqs not found on PATH.\n"
            "  macOS:  brew install mmseqs2\n"
            "Or pass --protein-clusters with a precomputed TSV, or "
            "--skip-protein to emit scaffold groups only."
        )

    # easy-cluster writes <prefix>_cluster.tsv, plus FASTA files we discard.
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        prefix = tmp / "clu"
        cmd = [
            exe, "easy-cluster", str(fasta), str(prefix), str(tmp / "work"),
            "--min-seq-id", str(min_seq_id),
            "-c", str(coverage),
            "--cov-mode", "0",       # coverage of both query and target
            "--cluster-mode", "0",   # greedy set cover
            "-s", str(sensitivity),  # low identity needs a sensitive prefilter
            "-v", "1",
        ]
        print("  " + " ".join(cmd))
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            sys.exit(f"mmseqs failed (exit {proc.returncode}):\n{proc.stderr[-2000:]}")

        tsv = prefix.with_name("clu_cluster.tsv")
        if not tsv.exists():
            sys.exit(f"mmseqs produced no cluster file at {tsv}")
        # Two columns, no header: representative accession, member accession.
        clu = pd.read_csv(tsv, sep="\t", header=None, names=["rep", "member"],
                          dtype=str)

    return dict(zip(clu["member"], clu["rep"]))


# --------------------------------------------------------------------------
# Scheme 3: substrate scaffolds
# --------------------------------------------------------------------------

def primary_substrate(side_smiles: str, stripper: CofactorStripper) -> str:
    """Largest component by heavy-atom count, after removing cofactors.

    If every component is a cofactor, fall back to the unstripped side, so that
    a reaction between cofactors still gets a group rather than being dropped.
    """
    stripped = stripper.strip(side_smiles)
    components = (stripped or side_smiles).split(".")

    best, best_key = "", (-1, "")
    for component in components:
        mol = Chem.MolFromSmiles(component)
        if mol is None:
            continue
        # Tie-break on the SMILES string so the choice is deterministic.
        key = (mol.GetNumHeavyAtoms(), component)
        if key > best_key:
            best, best_key = component, key
    return best


def scaffold_group(substrate_smiles: str) -> tuple[str, bool]:
    """Murcko scaffold SMILES, or the molecule itself if it has no rings.

    Returns (group, fell_back). RDKit returns an empty scaffold for acyclic
    molecules, which would otherwise pool every acyclic substrate together.
    """
    mol = Chem.MolFromSmiles(substrate_smiles)
    if mol is None:
        return substrate_smiles, True
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    smiles = Chem.MolToSmiles(scaffold) if scaffold is not None else ""
    if smiles:
        return smiles, False
    return Chem.MolToSmiles(mol), True


# --------------------------------------------------------------------------
# Scheme 4: transformation clusters
# --------------------------------------------------------------------------

def difference_fingerprints(
    df: pd.DataFrame, stripper: CofactorStripper, bits: int, radius: int
) -> np.ndarray:
    """Binary fingerprint of what each reaction changes, cofactors removed.

    The difference fingerprint is product_fp - substrate_fp; a nonzero entry
    means that substructure was created or destroyed. Cofactors are stripped so
    reactions are not judged similar merely for both using NADH.
    """
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=bits)
    rows = []
    for sub, prod in zip(df["substrate_smiles"], df["product_smiles"]):
        s = side_fingerprint(stripper.strip(sub), gen, bits)
        p = side_fingerprint(stripper.strip(prod), gen, bits)
        rows.append((p - s) != 0)
    return np.asarray(rows, dtype=np.float32)


def tanimoto_matrix(fp: np.ndarray) -> np.ndarray:
    """All-pairs Tanimoto: shared bits / bits in either."""
    intersection = fp @ fp.T
    size = fp.sum(axis=1)
    union = size[:, None] + size[None, :] - intersection
    return np.divide(
        intersection, union, out=np.zeros_like(intersection), where=union > 0
    )


def butina_clusters(sim: np.ndarray, threshold: float) -> np.ndarray:
    """Butina (leader) clustering: repeatedly take the point with the most
    unclustered neighbours as a centroid and absorb them.

    Chosen over single-linkage because linkage chains transitively: A near B
    and B near C would merge A with C however dissimilar they are, which is how
    component-identity grouping collapsed into one group holding 88% of rows.
    """
    neighbours = sim >= threshold
    # A point is always its own neighbour, so every point gets a cluster even
    # when it resembles nothing else. Without this, rows whose fingerprint is
    # all zeros (Tanimoto undefined, similarity 0 to everything including
    # themselves) fall through the loop unassigned.
    np.fill_diagonal(neighbours, True)
    labels = np.full(len(sim), -1)
    cluster_id = 0
    for i in np.argsort(-neighbours.sum(axis=1)):
        if labels[i] != -1:
            continue
        members = np.flatnonzero(neighbours[i] & (labels == -1))
        labels[members] = cluster_id
        cluster_id += 1
    return labels


# --------------------------------------------------------------------------

def describe(df: pd.DataFrame, column: str) -> None:
    """Group-size distribution: what matters is whether one group dominates."""
    sizes = df[column].value_counts()
    print(f"\n{column}: {len(sizes)} groups over {len(df)} rows")
    print(f"  size: median {int(sizes.median())} | mean {sizes.mean():.1f} "
          f"| max {int(sizes.max())}")
    print(f"  singletons: {int((sizes == 1).sum())} "
          f"({(sizes == 1).sum() / len(sizes):.1%} of groups)")
    print(f"  largest group holds {int(sizes.max())} rows "
          f"({sizes.max() / len(df):.1%} of all rows)")
    # A 20% test split cannot be built from groups that are individually larger
    # than 20% of the data, so flag that before split.py trips over it.
    if sizes.max() / len(df) > 0.2:
        print(f"  WARNING largest group exceeds 20% of rows; a held-out test "
              f"fraction below {sizes.max() / len(df):.0%} is impossible")
    print(f"  top 5: {sizes.head(5).to_dict()}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dataset", type=Path, default=Path("data/processed/dataset.tsv"))
    p.add_argument("--out", type=Path, default=Path("data/processed/groups.tsv"))
    p.add_argument("--interim", type=Path, default=Path("data/interim"))
    p.add_argument("--min-seq-id", type=float, default=0.30,
                   help="MMseqs2 identity threshold (default 0.30)")
    p.add_argument("--coverage", type=float, default=0.80,
                   help="MMseqs2 alignment coverage (default 0.80)")
    p.add_argument("--sensitivity", type=float, default=7.5,
                   help="MMseqs2 -s; high is needed at low identity")
    p.add_argument("--strip-tier", type=int, default=3, choices=[0, 1, 2, 3],
                   help="cofactor tiers stripped before picking the substrate")
    p.add_argument("--tanimoto", type=float, nargs="+", default=[0.4, 0.6],
                   help="thresholds for transformation clustering (scheme 4)")
    p.add_argument("--bits", type=int, default=1024,
                   help="fingerprint size for transformation clustering")
    p.add_argument("--radius", type=int, default=2)
    p.add_argument("--skip-protein", action="store_true",
                   help="emit scaffold groups only (no MMseqs2)")
    p.add_argument("--protein-clusters", type=Path,
                   help="precomputed accession<TAB>cluster TSV instead of MMseqs2")
    a = p.parse_args()

    df = pd.read_csv(a.dataset, sep="\t", dtype=str)
    print(f"{len(df)} rows from {a.dataset}")

    # --- scheme 3 ---
    stripper = CofactorStripper(a.strip_tier)
    df["primary_substrate"] = [
        primary_substrate(s, stripper) for s in df["substrate_smiles"]
    ]
    groups_and_flags = [scaffold_group(s) for s in df["primary_substrate"]]
    df["scaffold_group"] = [g for g, _ in groups_and_flags]
    n_fallback = sum(flag for _, flag in groups_and_flags)
    print(f"\nprimary substrate chosen after stripping tiers 1..{a.strip_tier}")
    print(f"  {n_fallback} rows ({n_fallback / len(df):.1%}) had no Murcko "
          f"scaffold (acyclic); grouped by their own canonical SMILES")
    describe(df, "scaffold_group")

    # --- scheme 4 ---
    print(f"\ntransformation clustering on difference fingerprints "
          f"({a.bits} bits, radius {a.radius}, cofactors stripped)")
    fp = difference_fingerprints(df, stripper, a.bits, a.radius)
    print(f"  bits changed per reaction: median "
          f"{int(np.median(fp.sum(axis=1)))}")
    # Reactions whose difference fingerprint is all zeros show no change that
    # the fingerprint can see, so arm B's features for them are identical.
    # Group them together explicitly: they must not straddle a split, and
    # Tanimoto cannot separate them.
    unchanged = fp.sum(axis=1) == 0
    print(f"  {int(unchanged.sum())} reactions show no fingerprint change "
          f"after stripping; grouped together as 'nochange'")
    sim = tanimoto_matrix(fp)
    tanimoto_columns = []
    for threshold in a.tanimoto:
        column = f"reaction_group_t{int(round(threshold * 100)):02d}"
        labels = butina_clusters(sim, threshold).astype(str)
        labels[unchanged] = "nochange"
        df[column] = labels
        tanimoto_columns.append(column)
        describe(df, column)
    del sim, fp

    # --- scheme 2 ---
    if a.skip_protein:
        df["protein_cluster"] = pd.NA
        print("\nprotein clustering skipped (--skip-protein)")
    else:
        if a.protein_clusters:
            clu = pd.read_csv(a.protein_clusters, sep="\t", header=None,
                              names=["member", "rep"], dtype=str)
            mapping = dict(zip(clu["member"], clu["rep"]))
            print(f"\nloaded {len(mapping)} cluster assignments from "
                  f"{a.protein_clusters}")
        else:
            fasta = a.interim / "proteins.fasta"
            n = write_fasta(df, fasta)
            print(f"\nwrote   {fasta} ({n} distinct accessions)")
            print(f"clustering at {a.min_seq_id:.0%} identity, "
                  f"{a.coverage:.0%} coverage:")
            mapping = mmseqs_cluster(fasta, a.min_seq_id, a.coverage,
                                     a.sensitivity)

        df["protein_cluster"] = df["accession"].map(mapping)
        missing = int(df["protein_cluster"].isna().sum())
        if missing:
            # Every input sequence should appear, at worst as its own singleton.
            sys.exit(f"{missing} accessions got no cluster; refusing to "
                     f"write a partial grouping")
        describe(df, "protein_cluster")

    cols = (["MASTER_ID", "accession", "ec_class", "protein_cluster",
             "scaffold_group"] + tanimoto_columns + ["primary_substrate"])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df[cols].to_csv(a.out, sep="\t", index=False)
    print(f"\nwrote   {a.out}")


if __name__ == "__main__":
    main()
