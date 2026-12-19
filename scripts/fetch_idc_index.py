#!/usr/bin/env python3
"""Fetch NCI IDC v26 index parquet files and open NLST clinical tables.

Copies ct_index.parquet, clinical_index.parquet, and nlst_{screen,ctab,ctabc,prsn}.parquet
into data/ using the idc-index Python client (no login required).
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from idc_index import IDCClient

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DEST = REPO_ROOT / "data"
CLINICAL_TABLES = ["nlst_screen", "nlst_ctab", "nlst_ctabc", "nlst_prsn"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dest", type=Path, default=DEFAULT_DEST, help="Destination directory (default: data)")
    args = ap.parse_args()

    args.dest.mkdir(parents=True, exist_ok=True)
    client = IDCClient()

    for idx_name in ("ct_index", "clinical_index"):
        print(f"Fetching IDC index: {idx_name}")
        client.fetch_index(idx_name)
        src = Path(client.indices_overview[idx_name]["file_path"])
        dst = args.dest / f"{idx_name}.parquet"
        shutil.copy2(src, dst)
        print(f"  Copied {src} -> {dst} ({dst.stat().st_size / (1024**2):.2f} MB)")

    for tbl in CLINICAL_TABLES:
        print(f"Loading clinical table: {tbl}")
        df = client.get_clinical_table(tbl)
        if df is None:
            raise SystemExit(f"ERROR: Could not load clinical table '{tbl}'")
        out_path = args.dest / f"{tbl}.parquet"
        df.to_parquet(out_path, index=False)
        print(f"  Saved {out_path} ({len(df):,} rows, {out_path.stat().st_size / 1024:.1f} KB)")

    print("Done.")


if __name__ == "__main__":
    main()
