# typical libraries
import argparse
from pathlib import Path
import cv2
import numpy as np

# my modules
from attachments.copy_paste import CopyPaster
from baseline.data import find_polyps, load_split
from preprocess.quality import photo_aug


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--size", type=int, default=352)
    ap.add_argument("--rows", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="../analysis/paste_preview.png")
    a = ap.parse_args()

    _, images, masks = load_split(Path(a.data_root) / "TrainDataset", a.size)
    polyps = find_polyps(masks)
    paster = CopyPaster(images, polyps, range(len(images)))
    aug = photo_aug(1.5, p=1.0)

    rng = np.random.default_rng(a.seed)
    targets = rng.choice(len(images), a.rows, replace=False)
    
    rows = []
    for t in targets:
        cells = [images[t]]
        for blend in ["alpha", "color", "poisson"]:
            paster.blend = blend
            img, _ = paster.paste(images[t], masks[t], 1, np.random.default_rng(int(t)), skip_img=int(t)) # same polyp and spot each time
            cells.append(img)
            
        cells.append(aug(image=cells[-1])["image"])
        rows.append(np.concatenate([np.pad(c[..., :3], ((4, 4), (4, 4), (0, 0)), constant_values=255) for c in cells], 1))

    # put the images together and save, for report/presentation
    grid = np.concatenate(rows, 0)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(a.out, cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    print(f"saved {a.out}: columns = target, alpha, color-matched, Poisson, Poisson + color changes")


if __name__ == "__main__":
    main()
