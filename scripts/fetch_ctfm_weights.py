#!/usr/bin/env python3
"""Download frozen 3D CT-FM feature extractor weights from Hugging Face.

Repository: project-lighter/ct_fm_feature_extractor (Apache-2.0, ungated).
Saves config.json, model.safetensors, and README.md into ctfm_ml/weights/.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DEST = REPO_ROOT / "ctfm_ml" / "weights"
HF_REPO_ID = "project-lighter/ct_fm_feature_extractor"
ALLOW_PATTERNS = ["config.json", "model.safetensors", "README.md"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dest", type=Path, default=DEFAULT_DEST, help="Destination directory (default: ctfm_ml/weights)")
    args = ap.parse_args()

    args.dest.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {HF_REPO_ID} -> {args.dest}")
    snapshot_download(
        repo_id=HF_REPO_ID,
        local_dir=str(args.dest),
        allow_patterns=ALLOW_PATTERNS,
    )
    for name in ALLOW_PATTERNS:
        p = args.dest / name
        if not p.exists():
            raise SystemExit(f"ERROR: Expected file missing after download: {p}")
        print(f"  Ready: {p} ({p.stat().st_size / (1024**2):.2f} MB)")
    print("Done.")


if __name__ == "__main__":
    main()
