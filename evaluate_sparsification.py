#!/usr/bin/env python3
"""Sparsification evaluation for uncertainty-aware Monodepth2.

Computes AUSE (Area Under Sparsification Error) and AURG (Area Under Random
Gain) on the Booster dataset, following Poggi et al. (CVPR 2020).

How sparsification works
------------------------
For a fraction f in [0, 1], we remove the f most uncertain pixels (sorted by
predicted sigma) and measure the mean depth error on the remaining pixels.
A well-calibrated uncertainty map should reduce the error faster than random
removal, because it correctly identifies the specular/reflective pixels where
photometric consistency fails.

Metrics
-------
AUSE  -- area between the sparsification curve and the oracle curve (lower is better).
         The oracle removes the highest-error pixels first; it is the theoretical best.
AURG  -- area between the random baseline and the sparsification curve (higher is better).
         Measures how much the uncertainty beats chance.

Usage
-----
python evaluate_sparsification.py \\
    --load_weights_folder /path/to/weights \\
    --data_path /path/to/booster \\
    --split_file splits/booster/test_files.txt \\
    [--plot_out sparsification.png] \\
    [--metrics_out metrics_spars.json]
"""

from __future__ import absolute_import, division, print_function

import argparse
import json
import os

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from layers import disp_to_depth
from utils import readlines
import networks
from datasets.booster_eval_dataset import BoosterEvalDataset


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Sparsification evaluation (AUSE / AURG) for uncertainty Monodepth2"
    )
    parser.add_argument("--load_weights_folder", type=str, required=True,
                        help="Folder containing encoder.pth and depth.pth")
    parser.add_argument("--data_path", type=str, required=True,
                        help="Path to processed Booster image root")
    parser.add_argument("--gt_data_path", type=str, default=None,
                        help="Path to Booster root with disp_00.npy / disp_02.npy. "
                             "Defaults to data_path if omitted.")
    parser.add_argument("--split_file", type=str, required=True,
                        help="Path to test_files.txt")
    parser.add_argument("--num_layers", type=int, default=18)
    parser.add_argument("--min_depth", type=float, default=1e-3)
    parser.add_argument("--max_depth", type=float, default=80.0)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--no_cuda", action="store_true")
    parser.add_argument(
        "--n_steps", type=int, default=50,
        help="Number of sparsification fractions to evaluate (default: 50)"
    )
    parser.add_argument(
        "--error_metric", type=str, default="abs_rel",
        choices=["abs_rel", "sq_rel", "rmse", "rmse_log"],
        help="Depth error metric used to build sparsification curves (default: abs_rel)"
    )
    parser.add_argument(
        "--plot_out", type=str, default=None,
        help="If set, save a sparsification curve PNG to this path"
    )
    parser.add_argument(
        "--metrics_out", type=str, default=None,
        help="If set, save AUSE/AURG as JSON to this path"
    )
    args = parser.parse_args()
    if args.gt_data_path is None:
        args.gt_data_path = args.data_path
    return args


# ---------------------------------------------------------------------------
# Per-pixel depth error helpers
# ---------------------------------------------------------------------------

def abs_rel_pixelwise(gt, pred):
    return np.abs(gt - pred) / gt

def sq_rel_pixelwise(gt, pred):
    return ((gt - pred) ** 2) / gt

def rmse_pixelwise(gt, pred):
    return (gt - pred) ** 2   # will sqrt the mean later

def rmse_log_pixelwise(gt, pred):
    return (np.log(gt) - np.log(pred)) ** 2


_ERROR_FN = {
    "abs_rel":  abs_rel_pixelwise,
    "sq_rel":   sq_rel_pixelwise,
    "rmse":     rmse_pixelwise,
    "rmse_log": rmse_log_pixelwise,
}


def _aggregate(errors, metric):
    """Convert raw pixel errors to a scalar, accounting for RMSE sqrt."""
    if metric in ("rmse", "rmse_log"):
        return np.sqrt(errors.mean())
    return errors.mean()


# ---------------------------------------------------------------------------
# Sparsification curve computation
# ---------------------------------------------------------------------------

def sparsification_curve(pixel_errors, pixel_uncertainties, n_steps=50):
    """Compute sparsification and oracle curves for a single image.

    Parameters
    ----------
    pixel_errors : 1-D array of per-pixel depth errors (N,)
    pixel_uncertainties : 1-D array of predicted sigma values (N,)
    n_steps : number of fractions to evaluate

    Returns
    -------
    fractions : array of shape (n_steps,) — fraction of pixels removed
    spars_errors : error after removing the most uncertain pixels
    oracle_errors : error after removing the highest-error pixels (theoretical best)
    random_errors : expected error after random removal (constant = full-set error)
    """
    n = len(pixel_errors)
    fractions = np.linspace(0, 0.95, n_steps)

    # Sort indices — ascending (least uncertain / lowest error first)
    uncertainty_order = np.argsort(pixel_uncertainties)   # least → most uncertain
    oracle_order      = np.argsort(pixel_errors)           # lowest → highest error

    spars_errors  = np.zeros(n_steps)
    oracle_errors = np.zeros(n_steps)
    random_errors = np.full(n_steps, pixel_errors.mean())  # expectation is constant

    for k, f in enumerate(fractions):
        n_remove = int(n * f)
        n_keep   = n - n_remove
        if n_keep < 1:
            n_keep = 1

        # Sparsification: remove the MOST uncertain pixels (tail of uncertainty_order)
        kept_spars  = pixel_errors[uncertainty_order[:n_keep]]
        # Oracle: remove the highest-error pixels (tail of oracle_order)
        kept_oracle = pixel_errors[oracle_order[:n_keep]]

        spars_errors[k]  = kept_spars.mean()
        oracle_errors[k] = kept_oracle.mean()

    return fractions, spars_errors, oracle_errors, random_errors


def compute_ause_aurg(fractions, spars_errors, oracle_errors, random_errors):
    """Compute AUSE and AURG via trapezoidal integration.

    AUSE = integral(spars_errors - oracle_errors)   [lower is better]
    AURG = integral(random_errors - spars_errors)   [higher is better]
    """
    ause = np.trapz(spars_errors - oracle_errors, fractions)
    aurg = np.trapz(random_errors - spars_errors,  fractions)
    return float(ause), float(aurg)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    device = torch.device(
        "cpu" if args.no_cuda or not torch.cuda.is_available() else "cuda"
    )

    args.load_weights_folder = os.path.expanduser(args.load_weights_folder)
    encoder_path  = os.path.join(args.load_weights_folder, "encoder.pth")
    decoder_path  = os.path.join(args.load_weights_folder, "depth.pth")

    for p in (encoder_path, decoder_path):
        if not os.path.isfile(p):
            raise FileNotFoundError("Missing weights file: {}".format(p))

    print("-> Loading weights from {}".format(args.load_weights_folder))

    encoder_dict = torch.load(encoder_path, map_location=device)
    eval_h = int(encoder_dict["height"])
    eval_w = int(encoder_dict["width"])

    filenames = readlines(args.split_file)
    if not filenames:
        raise RuntimeError("No entries in split file: {}".format(args.split_file))

    dataset = BoosterEvalDataset(
        data_path=args.data_path,
        gt_data_path=args.gt_data_path,
        filenames=filenames,
        height=eval_h,
        width=eval_w,
    )
    dataloader = DataLoader(
        dataset, batch_size=1, shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    encoder = networks.ResnetEncoder(args.num_layers, False)
    depth_decoder = networks.DepthDecoder(
        encoder.num_ch_enc,
        use_uncertainty=True,   # required for sparsification eval
    )

    model_dict = encoder.state_dict()
    encoder.load_state_dict({k: v for k, v in encoder_dict.items() if k in model_dict})
    depth_decoder.load_state_dict(torch.load(decoder_path, map_location=device))

    encoder.to(device).eval()
    depth_decoder.to(device).eval()

    error_fn = _ERROR_FN[args.error_metric]
    fractions = np.linspace(0, 0.95, args.n_steps)

    all_spars  = []
    all_oracle = []
    all_random = []
    n_skipped  = 0

    print("-> Running sparsification evaluation  (metric: {}, steps: {})".format(
        args.error_metric, args.n_steps))

    with torch.no_grad():
        for data in dataloader:
            image    = data["image"].to(device)        # [1,3,H,W]
            disp_gt  = data["disp_gt"].numpy()[0]      # [H_gt,W_gt]
            fx       = float(data["fx"].numpy()[0])
            baseline = float(data["baseline"].numpy()[0])

            outputs = depth_decoder(encoder(image))

            # --- depth prediction ---
            pred_disp, _ = disp_to_depth(
                outputs[("disp", 0)], args.min_depth, args.max_depth
            )
            pred_disp_np = pred_disp.cpu().numpy()[0, 0]  # [H,W]

            # --- uncertainty (sigma) ---
            if ("log_var", 0) not in outputs:
                raise RuntimeError(
                    "Model has no uncertainty head. "
                    "Make sure it was trained with --use_uncertainty."
                )
            log_var_np = outputs[("log_var", 0)].cpu().numpy()[0, 0]  # [H,W]

            # Resize predictions to GT resolution
            gt_h, gt_w = disp_gt.shape[:2]
            pred_disp_np = cv2.resize(pred_disp_np, (gt_w, gt_h))
            log_var_np   = cv2.resize(log_var_np,   (gt_w, gt_h))
            sigma_np     = np.exp(0.5 * log_var_np)   # std-dev (uncertainty proxy)

            pred_depth = 1.0 / np.maximum(pred_disp_np, 1e-12)

            # Valid GT mask
            valid = np.isfinite(disp_gt) & (disp_gt > 0)
            if not np.any(valid):
                n_skipped += 1
                continue

            gt_depth = np.zeros_like(disp_gt, dtype=np.float32)
            gt_depth[valid] = (fx * baseline) / disp_gt[valid]

            pred_valid = pred_depth[valid]
            gt_valid   = gt_depth[valid]
            sigma_valid = sigma_np[valid]

            # Median scaling (mono evaluation)
            ratio = np.median(gt_valid) / np.median(pred_valid)
            pred_valid = pred_valid * ratio
            pred_valid = np.clip(pred_valid, args.min_depth, args.max_depth)
            gt_valid   = np.clip(gt_valid,   args.min_depth, args.max_depth)

            pixel_errors = error_fn(gt_valid, pred_valid)

            _, spars, oracle, random = sparsification_curve(
                pixel_errors, sigma_valid, n_steps=args.n_steps
            )
            all_spars.append(spars)
            all_oracle.append(oracle)
            all_random.append(random)

    if not all_spars:
        raise RuntimeError("No valid samples processed.")

    if n_skipped:
        print("[WARN] Skipped {} samples with no valid GT pixels.".format(n_skipped))

    # Mean curves across all images
    mean_spars  = np.array(all_spars).mean(0)
    mean_oracle = np.array(all_oracle).mean(0)
    mean_random = np.array(all_random).mean(0)

    ause, aurg = compute_ause_aurg(fractions, mean_spars, mean_oracle, mean_random)

    print("\n  Error metric : {}".format(args.error_metric))
    print("  Images evaluated : {}".format(len(all_spars)))
    print("  AUSE  (lower is better) : {:.6f}".format(ause))
    print("  AURG  (higher is better): {:.6f}".format(aurg))
    print()

    # ------------------------------------------------------------------
    # Optional JSON output
    # ------------------------------------------------------------------
    if args.metrics_out:
        out_dir = os.path.dirname(args.metrics_out)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        result = {
            "error_metric": args.error_metric,
            "n_images": len(all_spars),
            "ause": ause,
            "aurg": aurg,
            "fractions": fractions.tolist(),
            "mean_sparsification_curve": mean_spars.tolist(),
            "mean_oracle_curve":         mean_oracle.tolist(),
            "mean_random_curve":         mean_random.tolist(),
        }
        with open(args.metrics_out, "w") as f:
            json.dump(result, f, indent=2)
        print("-> Saved metrics to {}".format(args.metrics_out))

    # ------------------------------------------------------------------
    # Optional plot
    # ------------------------------------------------------------------
    if args.plot_out:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(7, 5))
            ax.plot(fractions, mean_random, "k--", linewidth=1.5, label="Random removal")
            ax.plot(fractions, mean_oracle, "g-",  linewidth=1.5, label="Oracle (best possible)")
            ax.plot(fractions, mean_spars,  "r-",  linewidth=2.0,
                    label="Uncertainty-guided (ours)")

            # Shade AUSE (red fill between sparsification and oracle)
            ax.fill_between(fractions, mean_oracle, mean_spars,
                            where=(mean_spars >= mean_oracle),
                            alpha=0.15, color="red",
                            label="AUSE = {:.4f}".format(ause))
            # Shade AURG (blue fill between random and sparsification)
            ax.fill_between(fractions, mean_spars, mean_random,
                            where=(mean_random >= mean_spars),
                            alpha=0.15, color="blue",
                            label="AURG = {:.4f}".format(aurg))

            ax.set_xlabel("Fraction of pixels removed (most uncertain first)")
            ax.set_ylabel("{} of remaining pixels".format(args.error_metric))
            ax.set_title("Sparsification Curve — Uncertainty Monodepth2 (Booster)")
            ax.legend(loc="upper right")
            ax.grid(True, linestyle="--", alpha=0.4)

            plot_dir = os.path.dirname(args.plot_out)
            if plot_dir:
                os.makedirs(plot_dir, exist_ok=True)
            fig.tight_layout()
            fig.savefig(args.plot_out, dpi=150)
            plt.close(fig)
            print("-> Saved sparsification plot to {}".format(args.plot_out))
        except ImportError:
            print("[WARN] matplotlib not available — skipping plot.")

    print("-> Done!")


if __name__ == "__main__":
    main()
