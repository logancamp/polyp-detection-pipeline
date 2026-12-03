from functools import partial

import numpy as np

# my modules
from attachments.style import FourierStyle
from preprocess.quality import photo_aug, quality_aug


def apply_steps(image, steps):
    # restyle the RGB channels only (a 4th depth channel is left unchanged)
    rgb = np.ascontiguousarray(image[..., :3])
    for step in steps:
        rgb = step(image=rgb)["image"]
    out = image.copy()
    out[..., :3] = rgb
    return out


def make_stress(mode, pool):
    # returns image -> restyled image, or None when off
    if mode == "none":
        return None

    steps = []
    if mode in ("color", "all"):
        steps.append(photo_aug(1.5, p=1.0))
    if mode in ("style", "all"):
        steps += [FourierStyle(pool, p=1.0), quality_aug()]

    return partial(apply_steps, steps=steps)