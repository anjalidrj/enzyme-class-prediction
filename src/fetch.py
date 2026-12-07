"""Download the raw inputs: Rhea TSV tables, and UniProt sequences.

Two stages, run separately, because the accession list we need comes out of the
Rhea join done in clean.py:

    python src/fetch.py rhea
    python src/fetch.py sequences --accessions data/interim/accessions.txt

Rhea schema note (verified against the real files, not assumed):
  rhea2ec.tsv              RHEA_ID  DIRECTION  MASTER_ID  ID   (ID = EC number)
  rhea2uniprot_sprot.tsv   RHEA_ID  DIRECTION  MASTER_ID  ID   (ID = accession)
  rhea-reaction-smiles.tsv NO HEADER: rhea_id <tab> reaction_smiles

Each reaction has a 'master' id (DIRECTION=UN) plus directional ids at
master+1 (left-to-right), +2 (right-to-left), +3 (bidirectional). EC numbers sit
on master ids; reaction SMILES sit only on directional ids. So the EC->SMILES
join goes through master+1. That is handled in clean.py, not here.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import requests

RHEA_BASE = "https://ftp.expasy.org/databases/rhea/tsv"
RHEA_FILES = ("rhea2ec.tsv", "rhea-reaction-smiles.tsv", "rhea2uniprot_sprot.tsv")

# UniProt's /accessions endpoint takes a comma-separated batch and returns one
# row per entry, so we avoid one HTTP request per protein.
UNIPROT_URL = "https://rest.uniprot.org/uniprotkb/accessions"
# 'fragment' flags entries whose sequence is known to be incomplete.
UNIPROT_FIELDS = "accession,sequence,length,fragment"
BATCH_SIZE = 200

TIMEOUT = 60
RETRIES = 4


def _get(url: str, params: dict | None = None) -> requests.Response:
    """GET with simple exponential backoff. Raises on persistent failure."""
    for attempt in range(RETRIES):
        try:
            r = requests.get(url, params=params, timeout=TIMEOUT)
            # 5xx and 429 are worth retrying; 4xx means we asked wrongly.
            if r.status_code < 500 and r.status_code != 429:
                r.raise_for_status()
                return r
            last = f"HTTP {r.status_code}"
        except requests.RequestException as exc:
            last = str(exc)
        if attempt < RETRIES - 1:
            wait = 2**attempt
            print(f"  retrying in {wait}s ({last})", file=sys.stderr)
            time.sleep(wait)
    raise RuntimeError(f"failed after {RETRIES} attempts: {url} ({last})")


def fetch_rhea(outdir: Path, force: bool) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    for name in RHEA_FILES:
        dest = outdir / name
        if dest.exists() and not force:
            print(f"have    {dest}  ({dest.stat().st_size / 1e6:.1f} MB)")
            continue
        print(f"get     {RHEA_BASE}/{name}")
        r = _get(f"{RHEA_BASE}/{name}")
        dest.write_bytes(r.content)
        print(f"wrote   {dest}  ({len(r.content) / 1e6:.1f} MB)")


def read_accessions(path: Path) -> list[str]:
    """One accession per line; blanks and # comments ignored. Order preserved."""
    seen: dict[str, None] = {}  # dict keeps insertion order and dedupes
    for line in path.read_text().splitlines():
        acc = line.strip()
        if acc and not acc.startswith("#"):
            seen[acc] = None
    return list(seen)


def fetch_sequences(acc_file: Path, dest: Path) -> None:
    accessions = read_accessions(acc_file)
    print(f"{len(accessions)} distinct accessions from {acc_file}")
    dest.parent.mkdir(parents=True, exist_ok=True)

    header: str | None = None
    rows: list[str] = []
    for i in range(0, len(accessions), BATCH_SIZE):
        batch = accessions[i : i + BATCH_SIZE]
        r = _get(
            UNIPROT_URL,
            params={
                "accessions": ",".join(batch),
                "fields": UNIPROT_FIELDS,
                "format": "tsv",
            },
        )
        lines = r.text.splitlines()
        if not lines:
            raise RuntimeError(f"empty response for batch starting {batch[0]}")
        if header is None:
            header = lines[0]
        elif lines[0] != header:
            raise RuntimeError(f"header changed mid-fetch: {lines[0]!r}")
        rows.extend(lines[1:])
        print(f"  {i + len(batch):>6}/{len(accessions)} accessions, {len(rows)} rows")

    dest.write_text("\n".join([header or ""] + rows) + "\n")
    print(f"wrote   {dest}  ({len(rows)} rows)")

    # Accessions can be obsolete, demerged or secondary, so the count can differ.
    returned = {line.split("\t", 1)[0] for line in rows}
    missing = [a for a in accessions if a not in returned]
    if missing:
        print(
            f"WARNING {len(missing)} accessions returned nothing, "
            f"e.g. {missing[:5]}",
            file=sys.stderr,
        )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="stage", required=True)

    pr = sub.add_parser("rhea", help="download the Rhea TSV tables")
    pr.add_argument("--outdir", type=Path, default=Path("data/raw"))
    pr.add_argument("--force", action="store_true", help="re-download if present")

    ps = sub.add_parser("sequences", help="fetch UniProt sequences for a list")
    ps.add_argument("--accessions", type=Path, default=Path("data/interim/accessions.txt"))
    ps.add_argument("--out", type=Path, default=Path("data/raw/sequences.tsv"))

    a = p.parse_args()
    if a.stage == "rhea":
        fetch_rhea(a.outdir, a.force)
    else:
        fetch_sequences(a.accessions, a.out)


if __name__ == "__main__":
    main()
