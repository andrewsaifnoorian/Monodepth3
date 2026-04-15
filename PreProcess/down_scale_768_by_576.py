from __future__ import annotations

"""
Prepare Booster balanced stereo data for Monodepth2 at 768x576.

What this script does
---------------------
- Reads Booster balanced stereo sequences
- Parses calib_00-02.xml for each sequence
- Resizes left/right images to 768x576 by default
- Computes Monodepth2-style normalized intrinsics K
- Saves per-sequence calibration files:
    - K_norm.npy
    - inv_K_norm.npy
    - K_pix.npy
    - stereo_T_left_to_right.npy
    - stereo_T_right_to_left.npy
    - calib.json

Notes
-----
- This script assumes you are using the BALANCED setup:
    left  = camera_00
    right = camera_02
- It uses the rectified projection matrices proj_matL / proj_matR.
- Resizing changes K in pixel units, but not the physical stereo transform.
- Normalized intrinsics K_norm stay the same under pure resize without crop.
- K_pix is written for the resized resolution.
- Units of baseline in Booster appear to be millimeters. By default this script
  converts to meters for stereo_T.

Example
-------
python prepare_booster_monodepth2_768x576.py \
    --input_root /path/to/Booster_labeled/train/balanced \
    --output_root /path/to/booster_md2/train_balanced_768x576
"""

import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image


def parse_opencv_matrix(node: ET.Element) -> np.ndarray:
    rows = int(node.find("rows").text)
    cols = int(node.find("cols").text)
    data = node.find("data").text.strip().split()
    arr = np.array([float(x) for x in data], dtype=np.float64)
    return arr.reshape(rows, cols)


def parse_booster_calib(xml_path: Path) -> dict:
    tree = ET.parse(xml_path)
    root = tree.getroot()

    mtxL = parse_opencv_matrix(root.find("mtxL"))
    mtxR = parse_opencv_matrix(root.find("mtxR"))
    rectL = parse_opencv_matrix(root.find("rectL"))
    rectR = parse_opencv_matrix(root.find("rectR"))
    projL = parse_opencv_matrix(root.find("proj_matL"))
    projR = parse_opencv_matrix(root.find("proj_matR"))
    distL = parse_opencv_matrix(root.find("distL"))
    distR = parse_opencv_matrix(root.find("distR"))

    wL = int(root.find("wL").text)
    hL = int(root.find("hL").text)
    wR = int(root.find("wR").text)
    hR = int(root.find("hR").text)
    baselineLR = float(root.find("baselineLR").text)

    return {
        "mtxL": mtxL,
        "mtxR": mtxR,
        "rectL": rectL,
        "rectR": rectR,
        "projL": projL,
        "projR": projR,
        "distL": distL,
        "distR": distR,
        "wL": wL,
        "hL": hL,
        "wR": wR,
        "hR": hR,
        "baselineLR": baselineLR,
    }


def infer_baseline_from_projection(projR: np.ndarray) -> float:
    """
    For rectified stereo:
        P_right = [[fx, 0, cx, -fx * B],
                   [ 0,fy, cy,      0 ],
                   [ 0, 0,  1,      0 ]]
    so B = -P[0,3] / P[0,0]
    """
    fx = projR[0, 0]
    tx = projR[0, 3]
    baseline = -tx / fx
    return float(baseline)


def make_intrinsics_from_proj(
    projL: np.ndarray,
    orig_w: int,
    orig_h: int,
    target_w: int,
    target_h: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns:
        K_pix  : 4x4 intrinsics in resized pixel units
        K_norm : 4x4 normalized intrinsics for Monodepth2

    Under pure resize (no crop/pad), normalized intrinsics are unchanged:
        [[fx/W, 0,    cx/W, 0],
         [0,    fy/H, cy/H, 0],
         [0,    0,    1,    0],
         [0,    0,    0,    1]]
    """
    fx = float(projL[0, 0])
    fy = float(projL[1, 1])
    cx = float(projL[0, 2])
    cy = float(projL[1, 2])

    sx = target_w / float(orig_w)
    sy = target_h / float(orig_h)

    K_pix = np.eye(4, dtype=np.float32)
    K_pix[0, 0] = fx * sx
    K_pix[1, 1] = fy * sy
    K_pix[0, 2] = cx * sx
    K_pix[1, 2] = cy * sy

    K_norm = np.eye(4, dtype=np.float32)
    K_norm[0, 0] = fx / float(orig_w)
    K_norm[1, 1] = fy / float(orig_h)
    K_norm[0, 2] = cx / float(orig_w)
    K_norm[1, 2] = cy / float(orig_h)

    return K_pix, K_norm


def make_stereo_T(
    baseline: float,
    baseline_unit_scale: float = 0.001,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Creates left->right and right->left stereo transforms.
    """
    B = baseline * baseline_unit_scale

    T_left_to_right = np.eye(4, dtype=np.float32)
    T_left_to_right[0, 3] = -B

    T_right_to_left = np.eye(4, dtype=np.float32)
    T_right_to_left[0, 3] = B

    return T_left_to_right, T_right_to_left


def resize_image(src: Path, dst: Path, width: int, height: int) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im:
        im = im.convert("RGB")
        im = im.resize((width, height), resample=Image.LANCZOS)
        im.save(dst)


def list_images(folder: Path) -> list[Path]:
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    return sorted([p for p in folder.iterdir() if p.suffix.lower() in exts])


def process_sequence(
    seq_dir: Path,
    output_root: Path,
    width: int,
    height: int,
    baseline_unit_scale: float,
    resize_images_flag: bool,
) -> None:
    calib_path = seq_dir / "calib_00-02.xml"
    left_dir = seq_dir / "camera_00"
    right_dir = seq_dir / "camera_02"

    if not calib_path.exists():
        print(f"[WARN] Missing calibration: {calib_path}")
        return
    if not left_dir.exists() or not right_dir.exists():
        print(f"[WARN] Missing camera folders in: {seq_dir}")
        return

    calib = parse_booster_calib(calib_path)

    projL = calib["projL"]
    projR = calib["projR"]
    orig_w = calib["wL"]
    orig_h = calib["hL"]

    K_pix, K_norm = make_intrinsics_from_proj(
        projL=projL,
        orig_w=orig_w,
        orig_h=orig_h,
        target_w=width,
        target_h=height,
    )
    inv_K_norm = np.linalg.inv(K_norm).astype(np.float32)

    baseline_from_proj = infer_baseline_from_projection(projR)
    baseline_from_field = calib["baselineLR"]

    T_lr, T_rl = make_stereo_T(
        baseline=baseline_from_proj,
        baseline_unit_scale=baseline_unit_scale,
    )

    seq_out = output_root / seq_dir.name
    seq_out.mkdir(parents=True, exist_ok=True)

    np.save(seq_out / "K_pix.npy", K_pix)
    np.save(seq_out / "K_norm.npy", K_norm)
    np.save(seq_out / "inv_K_norm.npy", inv_K_norm)
    np.save(seq_out / "stereo_T_left_to_right.npy", T_lr)
    np.save(seq_out / "stereo_T_right_to_left.npy", T_rl)

    meta = {
        "sequence": seq_dir.name,
        "original_size": {"width": orig_w, "height": orig_h},
        "target_size": {"width": width, "height": height},
        "resize_scale": {
            "x": width / float(orig_w),
            "y": height / float(orig_h),
        },
        "K_pix": K_pix.tolist(),
        "K_norm": K_norm.tolist(),
        "inv_K_norm": inv_K_norm.tolist(),
        "baseline_from_proj": baseline_from_proj,
        "baseline_from_field": baseline_from_field,
        "baseline_unit_scale_for_T": baseline_unit_scale,
        "stereo_T_left_to_right": T_lr.tolist(),
        "stereo_T_right_to_left": T_rl.tolist(),
    }
    with open(seq_out / "calib.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    if resize_images_flag:
        left_out = seq_out / "camera_00"
        right_out = seq_out / "camera_02"

        left_imgs = list_images(left_dir)
        right_imgs = list_images(right_dir)

        if len(left_imgs) != len(right_imgs):
            print(
                f"[WARN] Different number of left/right images in {seq_dir.name}: "
                f"{len(left_imgs)} vs {len(right_imgs)}"
            )

        for p in left_imgs:
            resize_image(p, left_out / p.name, width, height)
        for p in right_imgs:
            resize_image(p, right_out / p.name, width, height)

    print(
        f"[OK] {seq_dir.name}: "
        f"orig={orig_w}x{orig_h} -> target={width}x{height}, "
        f"Kfx={K_pix[0, 0]:.3f}, Kfy={K_pix[1, 1]:.3f}, "
        f"cx={K_pix[0, 2]:.3f}, cy={K_pix[1, 2]:.3f}, "
        f"Bproj={baseline_from_proj:.6f}, Bfield={baseline_from_field:.6f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_root",
        type=str,
        required=True,
        help="Path to Booster balanced split, e.g. Booster_labeled/train/balanced",
    )
    parser.add_argument(
        "--output_root",
        type=str,
        required=True,
        help="Where resized data and calibration files will be written",
    )
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--height", type=int, default=576)
    parser.add_argument(
        "--baseline_unit_scale",
        type=float,
        default=0.001,
        help="Scale applied to Booster baseline when building stereo_T. Use 0.001 if baseline is in mm and you want meters.",
    )
    parser.add_argument(
        "--no_resize_images",
        action="store_true",
        help="Only write calibration outputs, do not resize/copy images",
    )

    args = parser.parse_args()

    input_root = Path(args.input_root)
    output_root = Path(args.output_root)

    if not input_root.exists():
        raise FileNotFoundError(f"Input root does not exist: {input_root}")

    if args.width % 32 != 0 or args.height % 32 != 0:
        raise ValueError("Width and height must both be multiples of 32 for Monodepth2")

    seq_dirs = [p for p in sorted(input_root.iterdir()) if p.is_dir()]
    if not seq_dirs:
        raise RuntimeError(f"No sequence directories found in: {input_root}")

    for seq_dir in seq_dirs:
        process_sequence(
            seq_dir=seq_dir,
            output_root=output_root,
            width=args.width,
            height=args.height,
            baseline_unit_scale=args.baseline_unit_scale,
            resize_images_flag=not args.no_resize_images,
        )


if __name__ == "__main__":
    main()
