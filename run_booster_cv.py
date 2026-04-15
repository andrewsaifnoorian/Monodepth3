#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional


METRIC_NAMES = ["abs_rel", "sq_rel", "rmse", "rmse_log", "a1", "a2", "a3"]


def run_command(
    cmd: List[str], cwd: Optional[Path] = None, capture: bool = False
) -> subprocess.CompletedProcess:
    print("\n[RUN]", " ".join(cmd))
    return subprocess.run(
        cmd,
        check=True,
        cwd=str(cwd) if cwd else None,
        capture_output=capture,
        text=True,
    )


def parse_metrics_from_text(text: str) -> Dict[str, float]:
    """
    Parse common Monodepth2 metric lines from stdout/stderr.

    Expected patterns like:
      abs_rel: 0.123
      rmse = 4.56
      a1: 0.89
    """
    metrics: Dict[str, float] = {}
    for name in METRIC_NAMES:
        match = re.search(rf"\b{name}\b\s*[:=]\s*([-+eE0-9.]+)", text)
        if match:
            metrics[name] = float(match.group(1))
    return metrics


def append_row(csv_path: Path, row: Dict[str, object], fieldnames: List[str]) -> None:
    exists = csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def summarize_results(raw_csv: Path, summary_csv: Path) -> None:
    rows: List[Dict[str, str]] = []
    with open(raw_csv, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    if not rows:
        print("[WARN] No rows found in raw results CSV; skipping summary.")
        return

    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        fieldnames = ["model"]
        for m in METRIC_NAMES:
            fieldnames.extend([f"{m}_mean", f"{m}_std"])
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        out: Dict[str, object] = {"model": "standard_monodepth2"}
        for m in METRIC_NAMES:
            vals = []
            for row in rows:
                v = row.get(m, "")
                if v not in ("", None):
                    vals.append(float(v))
            if vals:
                out[f"{m}_mean"] = statistics.mean(vals)
                out[f"{m}_std"] = statistics.pstdev(vals) if len(vals) > 1 else 0.0
            else:
                out[f"{m}_mean"] = ""
                out[f"{m}_std"] = ""
        writer.writerow(out)


def find_weights_folder(base_dir: Path) -> Path:
    """
    Tries a few common Monodepth2 weight folder names.
    Adjust this if your training code saves elsewhere.
    """
    candidates = [
        base_dir / "weights_best",
        base_dir / "models" / "weights_best",
        base_dir / "weights_19",
        base_dir / "models" / "weights_19",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Could not find weights folder under {base_dir}. "
        f"Checked: {', '.join(str(p) for p in candidates)}"
    )


def build_train_cmd(
    python_exe: str,
    train_script: Path,
    data_path: Path,
    split_arg: str,
    model_name: str,
    extra_args: List[str],
) -> List[str]:
    cmd = [
        python_exe,
        str(train_script),
        "--data_path",
        str(data_path),
        "--split",
        split_arg,
        "--model_name",
        model_name,
    ]
    cmd.extend(extra_args)
    return cmd


def build_eval_cmd(
    python_exe: str,
    eval_script: Path,
    data_path: Path,
    test_split_file: Path,
    weights_folder: Path,
    extra_args: List[str],
    metrics_out: Optional[Path] = None,
) -> List[str]:
    cmd = [
        python_exe,
        str(eval_script),
        "--data_path",
        str(data_path),
        "--split_file",
        str(test_split_file),
        "--load_weights_folder",
        str(weights_folder),
    ]
    if metrics_out is not None:
        cmd.extend(["--metrics_out", str(metrics_out)])
    cmd.extend(extra_args)
    return cmd


def resolve_split_arg(splits_root: Path, fold_id: int, mode: str) -> str:
    """
    mode:
      - 'relative_name': returns 'booster_cv/fold_0'
      - 'absolute_path': returns full path to fold_0
    """
    fold_dir = splits_root / f"fold_{fold_id}"
    if mode == "relative_name":
        return str(Path(splits_root.name) / fold_dir.name)
    if mode == "absolute_path":
        return str(fold_dir)
    raise ValueError(f"Unknown split_arg_mode: {mode}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run 5-fold Booster CV for standard Monodepth2."
    )

    parser.add_argument("--python_exe", type=str, default=sys.executable)
    parser.add_argument(
        "--project_root",
        type=str,
        default=".",
        help="Working directory where train/eval scripts should run",
    )
    parser.add_argument(
        "--data_path",
        type=str,
        required=True,
        help="Path to processed Booster dataset root",
    )
    parser.add_argument(
        "--splits_root",
        type=str,
        required=True,
        help="Path to generated CV splits root, e.g. splits/booster_cv",
    )
    parser.add_argument(
        "--output_root",
        type=str,
        default="cv_runs_std",
        help="Where to store result CSVs",
    )
    parser.add_argument("--n_folds", type=int, default=5)

    parser.add_argument("--train_script", type=str, required=True)
    parser.add_argument("--eval_script", type=str, required=True)

    parser.add_argument(
        "--split_arg_mode",
        type=str,
        default="relative_name",
        choices=["relative_name", "absolute_path"],
        help=(
            "How to pass --split to train.py. "
            "'relative_name' -> booster_cv/fold_0 ; "
            "'absolute_path' -> C:/.../splits/booster_cv/fold_0"
        ),
    )

    parser.add_argument("--train_args", nargs="*", default=[])
    parser.add_argument("--eval_args", nargs="*", default=[])

    parser.add_argument("--skip_training", action="store_true")
    parser.add_argument("--skip_existing_eval", action="store_true")

    args = parser.parse_args()

    python_exe = args.python_exe
    project_root = Path(args.project_root).resolve()
    data_path = Path(args.data_path).resolve()
    splits_root = Path(args.splits_root).resolve()
    output_root = Path(args.output_root).resolve()
    train_script = Path(args.train_script).resolve()
    eval_script = Path(args.eval_script).resolve()

    output_root.mkdir(parents=True, exist_ok=True)

    raw_csv = output_root / "results_raw.csv"
    summary_csv = output_root / "results_summary.csv"

    fieldnames = ["fold", "model", "weights_folder"] + METRIC_NAMES

    for fold_id in range(args.n_folds):
        print(f"\n========== FOLD {fold_id} ==========")

        fold_dir = splits_root / f"fold_{fold_id}"
        if not fold_dir.exists():
            raise FileNotFoundError(f"Missing fold directory: {fold_dir}")

        test_split_file = fold_dir / "test_files.txt"
        if not test_split_file.exists():
            raise FileNotFoundError(f"Missing test split file: {test_split_file}")

        model_name = f"booster_std_fold_{fold_id}"
        run_dir = output_root / model_name
        run_dir.mkdir(parents=True, exist_ok=True)

        split_arg = resolve_split_arg(splits_root, fold_id, args.split_arg_mode)

        if not args.skip_training:
            train_cmd = build_train_cmd(
                python_exe=python_exe,
                train_script=train_script,
                data_path=data_path,
                split_arg=split_arg,
                model_name=model_name,
                extra_args=args.train_args,
            )
            run_command(train_cmd, cwd=project_root)

        metrics_json = run_dir / "metrics.json"

        if args.skip_existing_eval and metrics_json.exists():
            print(f"[SKIP] Using existing metrics: {metrics_json}")
            with open(metrics_json, "r", encoding="utf-8") as f:
                metrics = json.load(f)
        else:
            weights_folder = find_weights_folder(run_dir)

            eval_cmd = build_eval_cmd(
                python_exe=python_exe,
                eval_script=eval_script,
                data_path=data_path,
                test_split_file=test_split_file,
                weights_folder=weights_folder,
                extra_args=args.eval_args,
                metrics_out=metrics_json,
            )

            completed = run_command(eval_cmd, cwd=project_root, capture=True)
            combined_text = (completed.stdout or "") + "\n" + (completed.stderr or "")

            if metrics_json.exists():
                with open(metrics_json, "r", encoding="utf-8") as f:
                    metrics = json.load(f)
            else:
                metrics = parse_metrics_from_text(combined_text)
                with open(metrics_json, "w", encoding="utf-8") as f:
                    json.dump(metrics, f, indent=2)

            if not metrics:
                print("[WARN] Could not parse metrics from evaluation output.")
                print(combined_text)

        row = {
            "fold": fold_id,
            "model": "standard_monodepth2",
            "weights_folder": str(find_weights_folder(run_dir)),
            "abs_rel": metrics.get("abs_rel", ""),
            "sq_rel": metrics.get("sq_rel", ""),
            "rmse": metrics.get("rmse", ""),
            "rmse_log": metrics.get("rmse_log", ""),
            "a1": metrics.get("a1", ""),
            "a2": metrics.get("a2", ""),
            "a3": metrics.get("a3", ""),
        }
        append_row(raw_csv, row, fieldnames)

    summarize_results(raw_csv, summary_csv)

    print(f"\n[DONE] Raw results written to: {raw_csv}")
    print(f"[DONE] Summary results written to: {summary_csv}")


if __name__ == "__main__":
    main()
