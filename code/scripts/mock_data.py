# claude gen: mock data for testing errors, ready through and commented by me to verify
# standard libraries
import argparse
import os
import cv2
import numpy as np

# my modules
from baseline.data import TEST_SETS


# Make a tiny FAKE dataset in the PraNet folder layout, only to test that the code runs end to end.
# Blobs of different sizes/contrasts on a reddish background. Not real data - never report results from it.
def make_image(rng, S=256):
    bg = np.zeros((S, S, 3), np.float32)
    bg[:] = (170, 80, 70)
    bg += rng.normal(0, 12, (S, S, 3))
    bg = cv2.GaussianBlur(bg, (0, 0), 3)
    mask = np.zeros((S, S), np.uint8)
    for _ in range(rng.integers(1, 3)):
        kind = rng.choice(["large", "small", "flat"], p=[0.7, 0.2, 0.1])  # skewed toward large
        r = {"large": rng.uniform(30, 60), "small": rng.uniform(6, 12), "flat": rng.uniform(20, 35)}[kind]
        cx, cy = rng.uniform(r, S - r, 2)
        ax = (int(r), int(r * (0.35 if kind == "flat" else rng.uniform(0.7, 1.0))))
        m = np.zeros((S, S), np.uint8)
        cv2.ellipse(m, (int(cx), int(cy)), ax, rng.uniform(0, 180), 0, 360, 1, -1)
        contrast = 15 if kind == "flat" else 45
        bg[m > 0] += (contrast, contrast * 0.6, contrast * 0.3)
        mask |= m
    img = np.clip(bg, 0, 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR), mask * 255


def write_split(root, n, rng, img_dir="images", mask_dir="masks"):
    os.makedirs(os.path.join(root, img_dir), exist_ok=True)
    os.makedirs(os.path.join(root, mask_dir), exist_ok=True)
    for i in range(n):
        img, m = make_image(rng)
        cv2.imwrite(os.path.join(root, img_dir, f"{i:04d}.png"), img)
        cv2.imwrite(os.path.join(root, mask_dir, f"{i:04d}.png"), m)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="mock_data")
    ap.add_argument("--n_train", type=int, default=120)
    ap.add_argument("--n_test", type=int, default=20)
    a = ap.parse_args()
    
    rng = np.random.default_rng(0)
    write_split(os.path.join(a.out, "TrainDataset"), a.n_train, rng, "image", "mask")
    
    for t in TEST_SETS:
        write_split(os.path.join(a.out, "TestDataset", t), a.n_test, rng)
    
    print("mock data written to", a.out)
