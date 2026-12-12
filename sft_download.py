#!/usr/bin/env python3
"""Download SFT fine-tuning data.

Usage:
    python sft_download.py baby  --out /path/to/storage
    python sft_download.py ego4d --out /path/to/storage

baby  — downloads SAYCam + BabyView train/val finetune folders from Databrary
        (volume 1981, folders 78234 78235 78237 78238)
ego4d — downloads wsashawn/babyllava_v2_instruction_ft_Ego4D from HuggingFace
"""
import argparse
import sys
from pathlib import Path

DEVCV_FOLDERS = ["78234", "78235", "78237", "78238"]
EGO4D_REPO = "wsashawn/babyllava_v2_instruction_ft_Ego4D"


def download_baby(out):
    from track1_download import main as track1_main
    sys.argv = [sys.argv[0], "get", "1981"] + DEVCV_FOLDERS + ["--out", out]
    track1_main()


def download_ego4d(out):
    from huggingface_hub import snapshot_download
    print(f"Downloading {EGO4D_REPO} → {out}", flush=True)
    snapshot_download(
        repo_id=EGO4D_REPO,
        repo_type="dataset",
        local_dir=out,
    )
    print("Done.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", choices=["baby", "ego4d"],
                        help="Data source: baby (Databrary) or ego4d (HuggingFace)")
    parser.add_argument("--out", required=True, help="Output directory")
    args = parser.parse_args()

    Path(args.out).mkdir(parents=True, exist_ok=True)

    if args.source == "baby":
        download_baby(args.out)
    else:
        download_ego4d(args.out)


if __name__ == "__main__":
    main()
