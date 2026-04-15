from __future__ import absolute_import, division, print_function

import os
import numpy as np
import PIL.Image as pil

from .mono_dataset import MonoDataset


class BoosterDataset(MonoDataset):
    """Booster balanced stereo dataset for Monodepth2"""

    def __init__(self, *args, **kwargs):
        super(BoosterDataset, self).__init__(*args, **kwargs)

        # Full resolution of the preprocessed images is now whatever you resized to
        self.full_res_shape = (self.width, self.height)

        # Use left/right naming consistent with MonoDataset stereo logic
        self.side_map = {"l": "camera_00", "r": "camera_02"}

    def check_depth(self):
        return False

    def get_image_path(self, folder, frame_index, side):
        """
        folder: scene name, e.g. Bathroom
        frame_index: index into sorted image list
        side: 'l' or 'r'
        """
        camera_folder = self.side_map[side]
        img_folder = os.path.join(self.data_path, folder, camera_folder)

        # get sorted image list
        image_files = sorted(
            [
                f
                for f in os.listdir(img_folder)
                if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))
            ]
        )

        if frame_index < 0 or frame_index >= len(image_files):
            raise IndexError(
                "frame_index {} out of range for {} ({})".format(
                    frame_index, folder, camera_folder
                )
            )

        return os.path.join(img_folder, image_files[frame_index])

    def get_color(self, folder, frame_index, side, do_flip):
        color = self.loader(self.get_image_path(folder, frame_index, side))

        if do_flip:
            color = color.transpose(pil.FLIP_LEFT_RIGHT)

        return color

    def get_K(self, folder):
        k_path = os.path.join(self.data_path, folder, "K_norm.npy")
        return np.load(k_path).astype(np.float32)

    def get_stereo_T(self, folder, side, do_flip):
        """
        Returns transform from reference camera to opposite stereo camera.
        """
        if side == "l":
            t_path = os.path.join(self.data_path, folder, "stereo_T_left_to_right.npy")
            stereo_T = np.load(t_path).astype(np.float32)
        elif side == "r":
            t_path = os.path.join(self.data_path, folder, "stereo_T_right_to_left.npy")
            stereo_T = np.load(t_path).astype(np.float32)
        else:
            raise ValueError("side must be 'l' or 'r', got {}".format(side))

        # If image is horizontally flipped, the effective stereo direction reverses
        if do_flip:
            stereo_T = stereo_T.copy()
            stereo_T[0, 3] *= -1

        return stereo_T
