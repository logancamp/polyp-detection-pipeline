# color normalisation (--color_norm), all images
import cv2
import numpy as np


def gray_world(image):
    rgb = image.astype(np.float32)
    means = rgb.reshape(-1, 3).mean(0) + 1e-6
    rgb *= means.mean() / means
    return np.clip(rgb, 0, 255).astype(np.uint8)


def clahe(image, clip=2.0, tiles=8):
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def gray(image):
    g = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return np.repeat(g[..., None], 3, axis=2)


COLOR_NORMS = {"gray_world": gray_world, "clahe": clahe, "gray": gray}


def normalize_color(image, mode):
    # mode "none" = unchanged
    if mode == "none":
        return image
    out = image.copy()
    out[..., :3] = COLOR_NORMS[mode](np.ascontiguousarray(image[..., :3]))
    return out
