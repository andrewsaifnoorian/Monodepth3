#!/usr/bin/env python3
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


# cv2.setNumThreads(0)


def compute_errors(gt, pred):
    """
    Same metric definitions as Monodepth2 evaluate_depth.py
    """
    thresh = np.maximum((gt / pred), (pred / gt))
    a1 = (thresh < 1.25).mean()
    a2 = (thresh < 1.25**2).mean()
    a3 = (thresh < 1.25**3).mean()

    rmse = (gt - pred) ** 2
    rmse = np.sqrt(rmse.mean())

    rmse_log = (np.log(gt) - np.log(pred)) ** 2
    rmse_log = np.sqrt(rmse_log.mean())

    abs_rel = np.mean(np.abs(gt - pred) / gt)
    sq_rel = np.mean(((gt - pred) ** 2) / gt)

    return np.array([abs_rel, sq_rel, rmse, rmse_log, a1, a2, a3], dtype=np.float64)


def batch_post_process_disparity(l_disp, r_disp):
    """
    Same post-processing as Monodepthv1 / Monodepth2
    """
    _, h, w = l_disp.shape
    m_disp = 0.5 * (l_disp + r_disp)
    l, _ = np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, h))
    l_mask = (1.0 - np.clip(20 * (l - 0.05), 0, 1))[None, ...]
    r_mask = l_mask[:, :, ::-1]
    return r_mask * l_disp + l_mask * r_disp + (1.0 - l_mask - r_mask) * m_disp


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Monodepth2 on Booster")

    parser.add_argument(
        "--data_path",
        type=str,
        required=True,
        help="Path to processed Booster image root",
    )
    parser.add_argument(
        "--gt_data_path",
        type=str,
        default=None,
        help="Path to original Booster root containing disp_00.npy / disp_02.npy. "
        "Defaults to data_path if omitted.",
    )
    parser.add_argument(
        "--split_file", type=str, required=True, help="Path to test_files.txt"
    )
    parser.add_argument(
        "--load_weights_folder",
        type=str,
        required=True,
        help="Folder containing encoder.pth and depth.pth",
    )
    parser.add_argument("--num_layers", type=int, default=18, help="ResNet depth")
    parser.add_argument("--min_depth", type=float, default=1e-3)
    parser.add_argument("--max_depth", type=float, default=80.0)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="Use 1 unless you later optimize GT handling",
    )
    parser.add_argument("--no_cuda", action="store_true")
    parser.add_argument("--post_process", action="store_true")
    parser.add_argument(
        "--use_uncertainty",
        action="store_true",
        help="Set if the model was trained with --use_uncertainty (loads uncertainty head weights)",
    )
    parser.add_argument("--save_pred_disps", action="store_true")
    parser.add_argument("--pred_disps_out", type=str, default=None)
    parser.add_argument("--metrics_out", type=str, default=None)
    parser.add_argument(
        "--aggregate_by",
        type=str,
        default="scene",
        choices=["image", "scene"],
        help="Average per image or average scene means",
    )
    parser.add_argument(
        "--eval_mono",
        action="store_true",
        help="Use median scaling (default if neither is set)",
    )
    parser.add_argument(
        "--eval_stereo",
        action="store_true",
        help="Use stereo scaling baseline/0.1 instead of median scaling",
    )

    args = parser.parse_args()

    if not args.eval_mono and not args.eval_stereo:
        args.eval_mono = True

    if args.eval_mono and args.eval_stereo:
        raise ValueError("Choose only one of --eval_mono or --eval_stereo")

    if args.gt_data_path is None:
        args.gt_data_path = args.data_path

    return args


def main():
    opt = parse_args()

    device = torch.device(
        "cpu" if opt.no_cuda or not torch.cuda.is_available() else "cuda"
    )

    opt.load_weights_folder = os.path.expanduser(opt.load_weights_folder)
    if not os.path.isdir(opt.load_weights_folder):
        raise FileNotFoundError(
            "Cannot find folder at {}".format(opt.load_weights_folder)
        )

    encoder_path = os.path.join(opt.load_weights_folder, "encoder.pth")
    decoder_path = os.path.join(opt.load_weights_folder, "depth.pth")

    if not os.path.isfile(encoder_path):
        raise FileNotFoundError("Missing encoder weights: {}".format(encoder_path))
    if not os.path.isfile(decoder_path):
        raise FileNotFoundError("Missing decoder weights: {}".format(decoder_path))

    print("-> Loading weights from {}".format(opt.load_weights_folder))

    filenames = readlines(opt.split_file)
    if len(filenames) == 0:
        raise RuntimeError("No lines found in split file: {}".format(opt.split_file))

    encoder_dict = torch.load(encoder_path, map_location=device)

    eval_height = int(encoder_dict["height"])
    eval_width = int(encoder_dict["width"])

    dataset = BoosterEvalDataset(
        data_path=opt.data_path,
        gt_data_path=opt.gt_data_path,
        filenames=filenames,
        height=eval_height,
        width=eval_width,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=opt.batch_size,
        shuffle=False,
        num_workers=opt.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    encoder = networks.ResnetEncoder(opt.num_layers, False)
    depth_decoder = networks.DepthDecoder(
        encoder.num_ch_enc,
        use_uncertainty=opt.use_uncertainty,
    )

    model_dict = encoder.state_dict()
    encoder.load_state_dict({k: v for k, v in encoder_dict.items() if k in model_dict})
    depth_decoder.load_state_dict(torch.load(decoder_path, map_location=device))

    encoder.to(device)
    depth_decoder.to(device)
    encoder.eval()
    depth_decoder.eval()

    print("-> Evaluating Booster with input size {}x{}".format(eval_width, eval_height))
    if opt.eval_mono:
        print("   Mono evaluation - using median scaling")
    else:
        print("   Stereo evaluation - using per-scene baseline scaling")

    pred_disps_to_save = []
    sample_errors = []
    scene_to_errors = {}

    with torch.no_grad():
        for batch_idx, data in enumerate(dataloader):
            image = data["image"].to(device)  # [B,3,H,W]
            disp_gt = data["disp_gt"].numpy()  # [B,H_gt,W_gt]
            fx = data["fx"].numpy()  # [B]
            baseline = data["baseline"].numpy()  # [B]
            scenes = data["scene"]
            frame_indices = data["frame_index"].numpy()
            sides = data["side"]

            if opt.post_process:
                image_pp = torch.cat((image, torch.flip(image, [3])), 0)
                output = depth_decoder(encoder(image_pp))
                pred_disp, _ = disp_to_depth(
                    output[("disp", 0)], opt.min_depth, opt.max_depth
                )
                pred_disp = pred_disp.cpu()[:, 0].numpy()
                N = pred_disp.shape[0] // 2
                pred_disp = batch_post_process_disparity(
                    pred_disp[:N], pred_disp[N:, :, ::-1]
                )
            else:
                output = depth_decoder(encoder(image))
                pred_disp, _ = disp_to_depth(
                    output[("disp", 0)], opt.min_depth, opt.max_depth
                )
                pred_disp = pred_disp.cpu()[:, 0].numpy()

            batch_size = pred_disp.shape[0]

            for i in range(batch_size):
                gt_disp = disp_gt[i]
                gt_h, gt_w = gt_disp.shape[:2]

                pred_disp_i = pred_disp[i]
                pred_disp_i = cv2.resize(pred_disp_i, (gt_w, gt_h))
                pred_depth = 1.0 / np.maximum(pred_disp_i, 1e-12)

                gt_disp_i = gt_disp.astype(np.float32)
                valid_mask = np.isfinite(gt_disp_i) & (gt_disp_i > 0)

                if not np.any(valid_mask):
                    print(
                        "[WARN] No valid GT pixels for sample {} {} {}".format(
                            scenes[i], int(frame_indices[i]), sides[i]
                        )
                    )
                    continue

                gt_depth = np.zeros_like(gt_disp_i, dtype=np.float32)
                gt_depth[valid_mask] = (fx[i] * baseline[i]) / gt_disp_i[valid_mask]

                pred_depth_valid = pred_depth[valid_mask]
                gt_depth_valid = gt_depth[valid_mask]

                if opt.eval_mono:
                    # Median scaling as in standard Monodepth2 mono evaluation
                    ratio = np.median(gt_depth_valid) / np.median(pred_depth_valid)
                    pred_depth_valid = pred_depth_valid * ratio
                else:
                    # Stereo-trained Monodepth2 uses nominal baseline 0.1
                    # Convert to metric with scene-specific baseline/0.1
                    pred_depth_valid = pred_depth_valid * (baseline[i] / 0.1)

                pred_depth_valid = np.clip(
                    pred_depth_valid, opt.min_depth, opt.max_depth
                )
                gt_depth_valid = np.clip(gt_depth_valid, opt.min_depth, opt.max_depth)

                errors = compute_errors(gt_depth_valid, pred_depth_valid)
                sample_errors.append(errors)

                scene_name = scenes[i]
                scene_to_errors.setdefault(scene_name, []).append(errors)

                if opt.save_pred_disps:
                    pred_disps_to_save.append(
                        {
                            "scene": scene_name,
                            "frame_index": int(frame_indices[i]),
                            "side": sides[i],
                            "pred_disp": pred_disp_i,
                        }
                    )

    if len(sample_errors) == 0:
        raise RuntimeError("No valid evaluation samples were processed.")

    if opt.aggregate_by == "image":
        mean_errors = np.array(sample_errors).mean(0)
    else:
        scene_means = []
        for scene_name, errs in scene_to_errors.items():
            scene_means.append(np.array(errs).mean(0))
        mean_errors = np.array(scene_means).mean(0)

    metric_names = ["abs_rel", "sq_rel", "rmse", "rmse_log", "a1", "a2", "a3"]

    print("\n  " + ("{:>8} | " * 7).format(*metric_names))
    print(("&{: 8.3f}  " * 7).format(*mean_errors.tolist()) + "\\\\")
    print("\n-> Done!")

    metrics_dict = {
        "aggregate_by": opt.aggregate_by,
        "num_images": int(len(sample_errors)),
        "num_scenes": int(len(scene_to_errors)),
        "abs_rel": float(mean_errors[0]),
        "sq_rel": float(mean_errors[1]),
        "rmse": float(mean_errors[2]),
        "rmse_log": float(mean_errors[3]),
        "a1": float(mean_errors[4]),
        "a2": float(mean_errors[5]),
        "a3": float(mean_errors[6]),
    }

    if opt.metrics_out is not None:
        metrics_out_dir = os.path.dirname(opt.metrics_out)
        if metrics_out_dir:
            os.makedirs(metrics_out_dir, exist_ok=True)
        with open(opt.metrics_out, "w", encoding="utf-8") as f:
            json.dump(metrics_dict, f, indent=2)
        print("-> Saved metrics to {}".format(opt.metrics_out))

    if opt.save_pred_disps:
        out_path = opt.pred_disps_out
        if out_path is None:
            out_path = os.path.join(opt.load_weights_folder, "booster_pred_disps.npy")

        serializable = []
        for item in pred_disps_to_save:
            serializable.append(
                {
                    "scene": item["scene"],
                    "frame_index": item["frame_index"],
                    "side": item["side"],
                    "pred_disp": item["pred_disp"],
                }
            )

        np.save(out_path, np.array(serializable, dtype=object), allow_pickle=True)
        print("-> Saved predicted disparities to {}".format(out_path))


if __name__ == "__main__":
    main()
