#!/usr/bin/env python3
"""Download SFT fine-tuning data.

Usage:
    python sft_download.py baby  --out /path/to/storage
    python sft_download.py ego4d --out /path/to/storage
    python sft_download.py both  --out /path/to/storage

baby  — downloads SAYCam + BabyView train/val finetune folders from Databrary
        (volume 1981, folders 78234 78235 78237 78238); writes merged/ combining both sources
ego4d — downloads wsashawn/babyllava_v2_instruction_ft_Ego4D from HuggingFace into ego4d/
both  — downloads both and writes merged/ combining all three sources by matching filename
"""
import argparse
import json
import sys
import uuid
from pathlib import Path

DEVCV_FOLDERS = ["78234", "78235", "78237", "78238"]
EGO4D_REPO = "wsashawn/babyllava_v2_instruction_ft_Ego4D"
EGO4D_SUBDIR = "ego4d"
MERGED_SUBDIR = "merged"


def download_baby(out):
    from track1_download import main as track1_main
    sys.argv = [sys.argv[0], "get", "1981"] + DEVCV_FOLDERS + ["--out", str(out)]
    track1_main()


def download_ego4d(out):
    from huggingface_hub import snapshot_download
    dest = Path(out) / EGO4D_SUBDIR
    print(f"Downloading {EGO4D_REPO} → {dest}", flush=True)
    snapshot_download(repo_id=EGO4D_REPO, repo_type="dataset", local_dir=str(dest))
    print("Done.", flush=True)


def _load_jsons_from_dir(directory, path_prefix):
    """Yield (filename, entries) for each instruction-tuning JSON in directory."""
    for file in sorted(directory.iterdir()):
        if not file.is_file() or not file.name.endswith(".json"):
            continue
        try:
            data = json.loads(file.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if (
            not isinstance(data, list)
            or not data
            or not isinstance(data[0], dict)
            or "conversations" not in data[0]
        ):
            continue

        entries = []
        for entry in data:
            e = dict(entry)
            imgs = e.get("image", [])
            if isinstance(imgs, str):
                e["image"] = f"{path_prefix}/{imgs}"
            elif isinstance(imgs, list):
                e["image"] = [f"{path_prefix}/{img}" for img in imgs]
            entries.append(e)

        yield file.name, entries


def run_merge(out, include_ego4d):
    out = Path(out)
    merged_dir = out / MERGED_SUBDIR
    merged_dir.mkdir(parents=True, exist_ok=True)

    by_filename = {}

    # Baby data: one entry per Databrary folder
    baby_dirs = sorted(
        d for d in out.iterdir()
        if d.is_dir() and d.name.split("_")[0] in DEVCV_FOLDERS
    )
    for directory in baby_dirs:
        for filename, entries in _load_jsons_from_dir(directory, directory.name):
            by_filename.setdefault(filename, []).extend(entries)

    # Ego4D
    if include_ego4d:
        ego4d_dir = out / EGO4D_SUBDIR
        for filename, entries in _load_jsons_from_dir(ego4d_dir, EGO4D_SUBDIR):
            by_filename.setdefault(filename, []).extend(entries)

    for filename, entries in sorted(by_filename.items()):
        dest = merged_dir / filename
        if dest.exists():
            print(f"  Skipping existing: {filename}", flush=True)
            continue
        tmp = merged_dir / f".{filename}.{uuid.uuid4().hex}.tmp"
        try:
            with open(tmp, "x", encoding="utf-8") as f:
                json.dump(entries, f, ensure_ascii=False)
            tmp.rename(dest)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        print(f"  Merged {filename}: {len(entries):,} entries", flush=True)

    print(f"Merge done → {merged_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "source", choices=["baby", "ego4d", "both"],
        help="Data source to download",
    )
    parser.add_argument("--out", required=True, help="Output directory")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.source in ("baby", "both"):
        download_baby(out)
    if args.source in ("ego4d", "both"):
        download_ego4d(out)
    if args.source != "ego4d":
        run_merge(out, include_ego4d=(args.source == "both"))


if __name__ == "__main__":
    main()
