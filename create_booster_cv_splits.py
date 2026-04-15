#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import random
from pathlib import Path
from typing import Dict, List, Tuple

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def count_images(folder: Path) -> int:
    if not folder.exists() or not folder.is_dir():
        return 0
    return sum(
        1 for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )


def get_valid_scenes(data_root: Path) -> List[Path]:
    """
    Return valid scene directories under data_root.

    A scene is considered valid if it has:
      - camera_00
      - camera_02
      - K_norm.npy
      - stereo_T_left_to_right.npy
      - stereo_T_right_to_left.npy
    """
    scenes = sorted([p for p in data_root.iterdir() if p.is_dir()])
    valid_scenes = []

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
                f"[WARN] {scene.name}: left/right counts differ "
                f"({n_left} vs {n_right}); using first {n}"
            )

        valid_scenes.append(scene)

    if not valid_scenes:
        raise RuntimeError(f"No valid scene folders found under: {data_root}")

    return valid_scenes


def assign_scenes_to_folds(
    scenes: List[Path],
    n_folds: int,
    seed: int,
) -> Dict[int, List[Path]]:
    """
    Assign scenes to folds by shuffled round-robin.
    No balancing beyond scene-level grouping.
    """
    rng = random.Random(seed)
    shuffled = scenes[:]
    rng.shuffle(shuffled)

    folds: Dict[int, List[Path]] = {i: [] for i in range(n_folds)}
    for i, scene in enumerate(shuffled):
        fold_id = i % n_folds
        folds[fold_id].append(scene)

    for fold_id in folds:
        folds[fold_id] = sorted(folds[fold_id], key=lambda p: p.name)

    return folds


def choose_val_scenes(
    train_pool_scenes: List[Path],
    val_scene_ratio: float,
    seed: int,
    test_fold: int,
) -> Tuple[List[Path], List[Path]]:
    """
    Split train-pool scenes into train scenes and validation scenes.
    """
    if not train_pool_scenes:
        raise RuntimeError("Training pool is empty")

    rng = random.Random(seed + 1000 + test_fold)
    shuffled = train_pool_scenes[:]
    rng.shuffle(shuffled)

    n_val = max(1, math.ceil(len(shuffled) * val_scene_ratio))
    n_val = min(n_val, len(shuffled) - 1) if len(shuffled) > 1 else 1

    val_scenes = sorted(shuffled[:n_val], key=lambda p: p.name)
    train_scenes = sorted(shuffled[n_val:], key=lambda p: p.name)

    return train_scenes, val_scenes


def expand_scenes_to_lines(
    scenes: List[Path],
    side: str,
) -> List[str]:
    """
    Convert scenes into Monodepth2 split lines:
        scene_name frame_index side

    side can be: l, r, both
    """
    lines: List[str] = []

    for scene in scenes:
        left_dir = scene / "camera_00"
        right_dir = scene / "camera_02"

        n_left = count_images(left_dir)
        n_right = count_images(right_dir)
        n = min(n_left, n_right)

        for idx in range(n):
            if side in ("l", "both"):
                lines.append(f"{scene.name} {idx} l")
            if side in ("r", "both"):
                lines.append(f"{scene.name} {idx} r")

    return sorted(lines)


def write_lines(path: Path, lines: List[str]) -> None:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_scene_names(path: Path, scenes: List[Path]) -> None:
    names = [scene.name for scene in scenes]
    path.write_text("\n".join(names) + "\n", encoding="utf-8")


def summarize_scenes(scenes: List[Path]) -> Tuple[int, int]:
    """
    Returns:
      - number of scenes
      - total number of stereo frame indices available across scenes
        (before side expansion)
    """
    total_frames = 0
    for scene in scenes:
        n_left = count_images(scene / "camera_00")
        n_right = count_images(scene / "camera_02")
        total_frames += min(n_left, n_right)
    return len(scenes), total_frames


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create scene-level 5-fold CV split files for Booster data."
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
        default="splits/booster_cv",
        help="Output folder for fold directories",
    )
    parser.add_argument(
        "--n_folds",
        type=int,
        default=5,
        help="Number of cross-validation folds",
    )
    parser.add_argument(
        "--val_scene_ratio",
        type=float,
        default=0.1,
        help="Fraction of training-pool scenes to use for validation",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible scene assignment",
    )
    parser.add_argument(
        "--train_side",
        type=str,
        default="both",
        choices=["l", "r", "both"],
        help="Reference side to emit in training split files",
    )
    parser.add_argument(
        "--val_side",
        type=str,
        default="both",
        choices=["l", "r", "both"],
        help="Reference side to emit in validation split files",
    )
    parser.add_argument(
        "--test_side",
        type=str,
        default="l",
        choices=["l", "r", "both"],
        help="Reference side to emit in test split files",
    )
    args = parser.parse_args()

    data_root = Path(args.data_root)
    output_root = Path(args.output_root)

    if not data_root.exists():
        raise FileNotFoundError(f"Data root does not exist: {data_root}")

    if args.n_folds < 2:
        raise ValueError("--n_folds must be at least 2")

    if not (0.0 < args.val_scene_ratio < 1.0):
        raise ValueError("--val_scene_ratio must be between 0 and 1")

    valid_scenes = get_valid_scenes(data_root)
    print(f"[INFO] Found {len(valid_scenes)} valid scenes")

    if len(valid_scenes) < args.n_folds:
        raise RuntimeError(
            f"Need at least {args.n_folds} valid scenes, found {len(valid_scenes)}"
        )

    folds = assign_scenes_to_folds(
        scenes=valid_scenes,
        n_folds=args.n_folds,
        seed=args.seed,
    )

    output_root.mkdir(parents=True, exist_ok=True)

    # Write global fold assignment summary
    assignment_lines = ["scene,fold"]
    for fold_id in range(args.n_folds):
        for scene in folds[fold_id]:
            assignment_lines.append(f"{scene.name},{fold_id}")
    write_lines(output_root / "fold_assignments.csv", assignment_lines)

    # Build per-fold splits
    for test_fold in range(args.n_folds):
        fold_dir = output_root / f"fold_{test_fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)

        test_scenes = folds[test_fold]

        train_pool_scenes: List[Path] = []
        for fold_id in range(args.n_folds):
            if fold_id != test_fold:
                train_pool_scenes.extend(folds[fold_id])

        train_scenes, val_scenes = choose_val_scenes(
            train_pool_scenes=train_pool_scenes,
            val_scene_ratio=args.val_scene_ratio,
            seed=args.seed,
            test_fold=test_fold,
        )

        train_lines = expand_scenes_to_lines(train_scenes, side=args.train_side)
        val_lines = expand_scenes_to_lines(val_scenes, side=args.val_side)
        test_lines = expand_scenes_to_lines(test_scenes, side=args.test_side)

        write_lines(fold_dir / "train_files.txt", train_lines)
        write_lines(fold_dir / "val_files.txt", val_lines)
        write_lines(fold_dir / "test_files.txt", test_lines)

        write_scene_names(fold_dir / "train_scenes.txt", train_scenes)
        write_scene_names(fold_dir / "val_scenes.txt", val_scenes)
        write_scene_names(fold_dir / "test_scenes.txt", test_scenes)

        n_train_scenes, n_train_frames = summarize_scenes(train_scenes)
        n_val_scenes, n_val_frames = summarize_scenes(val_scenes)
        n_test_scenes, n_test_frames = summarize_scenes(test_scenes)

        summary = [
            f"fold={test_fold}",
            f"train_side={args.train_side}",
            f"val_side={args.val_side}",
            f"test_side={args.test_side}",
            f"train_scenes={n_train_scenes}",
            f"train_frames={n_train_frames}",
            f"train_samples={len(train_lines)}",
            f"val_scenes={n_val_scenes}",
            f"val_frames={n_val_frames}",
            f"val_samples={len(val_lines)}",
            f"test_scenes={n_test_scenes}",
            f"test_frames={n_test_frames}",
            f"test_samples={len(test_lines)}",
        ]
        write_lines(fold_dir / "summary.txt", summary)

        print(f"[OK] Created fold_{test_fold}")
        print(
            f"     train: {n_train_scenes} scenes, {n_train_frames} frames, {len(train_lines)} samples"
        )
        print(
            f"     val:   {n_val_scenes} scenes, {n_val_frames} frames, {len(val_lines)} samples"
        )
        print(
            f"     test:  {n_test_scenes} scenes, {n_test_frames} frames, {len(test_lines)} samples"
        )

    print(f"[DONE] Wrote scene-level CV splits to: {output_root}")


if __name__ == "__main__":
    main()
