from __future__ import absolute_import, division, print_function

import os
from pathlib import Path

import numpy as np
import PIL.Image as pil
import torch
from torch.utils.data import Dataset
from torchvision import transforms


class BoosterEvalDataset(Dataset):
    """
    Evaluation dataset for Booster.

    Expected split file lines:
        scene_name frame_index side

    Example:
        Bathroom 0 l

    Assumptions:
    - RGB images are under:
        <data_path>/<scene>/camera_00/*.png
        <data_path>/<scene>/camera_02/*.png

    - Ground-truth disparity maps are under:
        <gt_data_path>/<scene>/disp_00.npy
        <gt_data_path>/<scene>/disp_02.npy

      and are reused across all lighting/exposure variants in that scene.

    - Pixel intrinsics are under:
        <gt_data_path>/<scene>/K_pix.npy

    - Stereo transforms are under:
        <gt_data_path>/<scene>/stereo_T_left_to_right.npy
        <gt_data_path>/<scene>/stereo_T_right_to_left.npy
    """

    def __init__(self, data_path, gt_data_path, filenames, height, width):
        super(BoosterEvalDataset, self).__init__()

        self.data_path = Path(data_path)
        self.gt_data_path = Path(gt_data_path)
        self.filenames = filenames
        self.height = height
        self.width = width

        self.side_map = {"l": "camera_00", "r": "camera_02"}
        self.disp_map = {"l": "disp_00.npy", "r": "disp_02.npy"}
        self.stereo_t_map = {
            "l": "stereo_T_left_to_right.npy",
            "r": "stereo_T_right_to_left.npy",
        }

        self.to_tensor = transforms.ToTensor()
        self.resize = transforms.Resize(
            (self.height, self.width),
            interpolation=(
                pil.Resampling.LANCZOS if hasattr(pil, "Resampling") else pil.LANCZOS
            ),
        )

    def __len__(self):
        return len(self.filenames)

    def _get_image_path(self, scene, frame_index, side):
        camera_folder = self.side_map[side]
        img_folder = self.data_path / scene / camera_folder

        image_files = sorted(
            [
                f
                for f in os.listdir(img_folder)
                if f.lower().endswith(
                    (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
                )
            ]
        )

        if frame_index < 0 or frame_index >= len(image_files):
            raise IndexError(
                "frame_index {} out of range for scene {} ({})".format(
                    frame_index, scene, camera_folder
                )
            )

        return img_folder / image_files[frame_index]

    def __getitem__(self, index):
        line = self.filenames[index].strip().split()
        if len(line) != 3:
            raise ValueError(
                "Expected split line format 'scene frame_index side', got: {}".format(
                    self.filenames[index]
                )
            )

        scene, frame_index, side = line[0], int(line[1]), line[2]
        if side not in ("l", "r"):
            raise ValueError("side must be 'l' or 'r', got {}".format(side))

        # RGB image from processed/resized-image dataset root
        img_path = self._get_image_path(scene, frame_index, side)
        color = pil.open(img_path).convert("RGB")
        color_resized = self.resize(color)
        color_tensor = self.to_tensor(color_resized)

        # GT disparity comes from original dataset root
        # Calibration comes from processed dataset root
        scene_gt_dir = self.gt_data_path / scene
        scene_calib_dir = self.data_path / scene

        disp_gt_path = scene_gt_dir / self.disp_map[side]
        if not disp_gt_path.exists():
            raise FileNotFoundError(
                "Missing GT disparity file: {}".format(disp_gt_path)
            )

        k_pix_path = scene_calib_dir / "K_pix.npy"
        if not k_pix_path.exists():
            raise FileNotFoundError("Missing K_pix.npy: {}".format(k_pix_path))

        stereo_t_path = scene_calib_dir / self.stereo_t_map[side]
        if not stereo_t_path.exists():
            raise FileNotFoundError(
                "Missing stereo transform: {}".format(stereo_t_path)
            )

        disp_gt = np.load(disp_gt_path).astype(np.float32)  # (H, W)
        K_pix = np.load(k_pix_path).astype(np.float32)
        stereo_T = np.load(stereo_t_path).astype(np.float32)

        fx = float(K_pix[0, 0])
        baseline = float(abs(stereo_T[0, 3]))

        sample = {
            "image": color_tensor,
            "disp_gt": torch.from_numpy(disp_gt),
            "fx": torch.tensor(fx, dtype=torch.float32),
            "baseline": torch.tensor(baseline, dtype=torch.float32),
            "scene": scene,
            "frame_index": torch.tensor(frame_index, dtype=torch.int64),
            "side": side,
            "orig_height": torch.tensor(disp_gt.shape[0], dtype=torch.int64),
            "orig_width": torch.tensor(disp_gt.shape[1], dtype=torch.int64),
        }
        return sample
