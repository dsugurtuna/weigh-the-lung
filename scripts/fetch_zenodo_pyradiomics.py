#!/usr/bin/env python3
"""Download TotalSegmentator-on-NLST PyRadiomics features from Zenodo (record 13900142).

Verifies the archive MD5 checksum and extracts the 5 lung lobe parquets plus
Trachea.parquet and Aorta.parquet into data/lobes/pyradiomics_features_parquet/.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DEST = REPO_ROOT / "data"
ZENODO_URL = "https://zenodo.org/records/13900142/files/pyradiomics_features_parquet.zip?download=1"
ZIP_NAME = "pyradiomics_features_parquet.zip"
EXPECTED_MD5 = "fce128321e6d6fbd6771e1a90d6891b6"

NEEDED_MEMBERS = [
    "pyradiomics_features_parquet/Upper lobe of lung_Left.parquet",
    "pyradiomics_features_parquet/Lower lobe of lung_Left.parquet",
    "pyradiomics_features_parquet/Upper lobe of lung_Right.parquet",
    "pyradiomics_features_parquet/Middle lobe of right lung.parquet",
    "pyradiomics_features_parquet/Lower lobe of lung_Right.parquet",
    "pyradiomics_features_parquet/Trachea.parquet",
    "pyradiomics_features_parquet/Aorta.parquet",
]


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".part")
    with requests.get(url, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        with tmp_path.open("wb") as f, tqdm(
            total=total or None,
            unit="B",
            unit_scale=True,
            desc=out_path.name,
        ) as pbar:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))
    shutil.move(str(tmp_path), str(out_path))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dest", type=Path, default=DEFAULT_DEST, help="Destination directory (default: data)")
    ap.add_argument("--skip-download", action="store_true", help="Skip downloading if ZIP already exists")
    ap.add_argument("--skip-md5", action="store_true", help="Skip MD5 checksum verification")
    args = ap.parse_args()

    zip_path = args.dest / ZIP_NAME
    if not (args.skip_download and zip_path.exists()):
        print(f"Downloading {ZENODO_URL}\n  -> {zip_path}")
        download_file(ZENODO_URL, zip_path)
    else:
        print(f"Using existing archive: {zip_path}")

    if not args.skip_md5:
        actual = md5_file(zip_path)
        print(f"MD5 expected: {EXPECTED_MD5}\nMD5 actual:   {actual}")
        if actual != EXPECTED_MD5:
            raise SystemExit(f"ERROR: MD5 mismatch for {zip_path}")
        print("[PASS] MD5 verified.")

    extract_root = args.dest / "lobes"
    extract_root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        available = set(zf.namelist())
        for member in NEEDED_MEMBERS:
            if member not in available:
                raise SystemExit(f"ERROR: Missing expected member in archive: {member}")
            target = extract_root / member
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            print(f"Extracted: {target}")
    print("Done.")


if __name__ == "__main__":
    main()
