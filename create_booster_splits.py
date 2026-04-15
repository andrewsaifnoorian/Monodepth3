#!/usr/bin/env python3
from __future__ import annotations

import argparse
import random
from pathlib import Path

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def count_images(folder: Path) -> int:
    if not folder.exists() or not folder.is_dir():
        return 0
    return sum(
        1 for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create Monodepth2 split files for Booster processed stereo data."
    )
    parser.add_argument(
        "--data_root",
        type=str,
        required=True,
        help="Path to processed Booster root, e.g. PreProcess/Balanced_Processed",
    )
    parser.add_argument(
        "--output_root",
        type=str,
        default="splits/booster",
        help="Output folder for train_files.txt and val_files.txt",
    )
    parser.add_argument(
        "--val_ratio",
        type=float,
        default=0.2,
        help="Fraction of samples to put into validation split",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for reproducible shuffling"
    )
    parser.add_argument(
        "--side",
        type=str,
        default="l",
        choices=["l", "r", "both"],
        help="Reference side to emit in split files",
    )
    args = parser.parse_args()

    data_root = Path(args.data_root)
    output_root = Path(args.output_root)

    if not data_root.exists():
        raise FileNotFoundError(f"Data root does not exist: {data_root}")

    scenes = sorted([p for p in data_root.iterdir() if p.is_dir()])
    if not scenes:
        raise RuntimeError(f"No scene folders found under: {data_root}")

    lines = []
    for scene in scenes:
        left_dir = scene / "camera_00"
        right_dir = scene / "camera_02"
        k_path = scene / "K_norm.npy"
        t_lr = scene / "stereo_T_left_to_right.npy"
        t_rl = scene / "stereo_T_right_to_left.npy"

        if not (
            left_dir.exists()
            and right_dir.exists()
            and k_path.exists()
            and t_lr.exists()
            and t_rl.exists()
        ):
            print(f"[WARN] Skipping {scene.name}: missing required processed files")
            continue

        n_left = count_images(left_dir)
        n_right = count_images(right_dir)
        n = min(n_left, n_right)
        if n == 0:
            print(f"[WARN] Skipping {scene.name}: no stereo images found")
            continue
        if n_left != n_right:
            print(
                f"[WARN] {scene.name}: left/right counts differ ({n_left} vs {n_right}); using first {n}"
            )

        for idx in range(n):
            if args.side in ("l", "both"):
                lines.append(f"{scene.name} {idx} l")
            if args.side in ("r", "both"):
                lines.append(f"{scene.name} {idx} r")

    if not lines:
        raise RuntimeError("No split entries were created.")

    rng = random.Random(args.seed)
    rng.shuffle(lines)

    n_val = max(1, int(round(len(lines) * args.val_ratio)))
    n_val = min(n_val, len(lines) - 1) if len(lines) > 1 else 1

    val_lines = sorted(lines[:n_val])
    train_lines = sorted(lines[n_val:])

    output_root.mkdir(parents=True, exist_ok=True)
    train_path = output_root / "train_files.txt"
    val_path = output_root / "val_files.txt"

    train_path.write_text("\n".join(train_lines) + "\n", encoding="utf-8")
    val_path.write_text("\n".join(val_lines) + "\n", encoding="utf-8")

    print(f"[OK] Wrote {len(train_lines)} training lines to {train_path}")
    print(f"[OK] Wrote {len(val_lines)} validation lines to {val_path}")
    print(
        f"[INFO] Total samples: {len(lines)} | side={args.side} | val_ratio={args.val_ratio}"
    )


if __name__ == "__main__":
    main()
