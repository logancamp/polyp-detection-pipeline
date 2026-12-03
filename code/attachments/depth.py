# test for depth maps as a 4th channel (--depth), claude helped last minute, not helpful
# Depth as a 4th input channel (--depth)
from pathlib import Path
import cv2
import numpy as np


def depth_path(image_path, data_root, depth_dir):
    rel = Path(image_path).resolve().relative_to(Path(data_root).resolve())
    return Path(depth_dir) / rel.with_suffix(".png")


def add_depth(image, image_path, data_root, depth_dir):
    # append the precomputed depth map as a 4th channel (resized to the image if needed)
    p = depth_path(image_path, data_root, depth_dir)
    d = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    
    if d is None:
        raise FileNotFoundError(f"no depth map at {p}: run scripts/precompute_depth.py first")
    
    if d.shape != image.shape[:2]:
        d = cv2.resize(d, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
        
    return np.concatenate([image[..., :3], d[..., None]], axis=2)
