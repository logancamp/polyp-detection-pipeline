import argparse
from pathlib import Path
import cv2
import numpy as np
import torch
from transformers import pipeline
from attachments.depth import depth_path
from PIL import Image

IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".bmp"}


def all_images(data_root):
    root = Path(data_root)
    for split in ["TrainDataset", "TestDataset"]:
        for p in sorted((root / split).rglob("*")):
            if p.suffix.lower() in IMG_EXT and p.parent.name in ("image", "images"):
                yield p


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--depth_dir", default="data/depth")
    ap.add_argument("--model", default="depth-anything/Depth-Anything-V2-Small-hf", help="Hugging Face model id, or 'fake'")
    ap.add_argument("--download_only", action="store_true", help="download the model weights and stop")
    a = ap.parse_args()

    estimator = None
    if a.model != "fake":
        estimator = pipeline("depth-estimation", model=a.model, device=0 if torch.cuda.is_available() else -1)
        if a.download_only:
            print("model downloaded")
            return

    done = 0
    for p in all_images(a.data_root):
        out = depth_path(p, a.data_root, a.depth_dir)
        if out.exists():
            continue
        
        out.parent.mkdir(parents=True, exist_ok=True)
        rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        
        if estimator is None: # fake: blurred grayscale
            d = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (0, 0), 5).astype(np.float32)
        
        else:
            d = np.asarray(estimator(Image.fromarray(rgb))["predicted_depth"].squeeze(), dtype=np.float32)
            d = cv2.resize(d, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
        
        d = (d - d.min()) / (d.max() - d.min() + 1e-6) * 255 # 0-255 per image
        cv2.imwrite(str(out), d.astype(np.uint8))
        
        done += 1
        if done % 200 == 0:
            print(f"{done} depth maps written", flush=True)
    print(f"done: {done} new depth maps in {a.depth_dir}")


if __name__ == "__main__":
    main()
