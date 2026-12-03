# baseline/data.py
import cv2
import numpy as np
from torch.utils.data import Dataset
from dataclasses import dataclass
from pathlib import Path

# my modules
from baseline.augment import TO_TENSOR, rgbd_aug, standard_aug

TEST_SETS = ["Kvasir", "CVC-ClinicDB", "CVC-ColonDB", "CVC-300", "ETIS-LaribPolypDB"]
SEEN = ["Kvasir", "CVC-ClinicDB"] # same hospitals as the training data
UNSEEN = ["CVC-ColonDB", "CVC-300", "ETIS-LaribPolypDB"] # held-out hospitals (generalization)
IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".bmp"}


def list_pairs(split_dir):
    split_dir = Path(split_dir)

    # find the image and mask subfolders, or throw an error if neither is found
    # PraNet uses "image" and "mask" labels
    def files_in(*names):
        for n in names:
            if (split_dir / n).is_dir():
                return {p.stem: p for p in sorted((split_dir / n).iterdir()) if p.suffix.lower() in IMG_EXT}
        raise FileNotFoundError(f"none of {names} found in {split_dir}")

    # find the images and masks, and return a list of pairs
    imgs, masks = files_in("image", "images"), files_in("mask", "masks")
    return [(imgs[s], masks[s]) for s in sorted(imgs.keys() & masks.keys())]


def read_image(path):
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def read_mask(path):
    return (cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)


def load_split(split_dir, size, subset=0, prep=None):
    # load every image + mask in a folder, resized to size x size
    # the whole PraNet set fits in RAM
    # subset > 0 keeps a fixed random subset
    pairs = list_pairs(split_dir)
    if subset:
        keep = np.random.default_rng(1234).choice(len(pairs), subset, replace=False)  # same for every run
        pairs = [pairs[i] for i in sorted(keep)]
    
    # preprocessing: depth channel, frame crop, color normalisation) before resizing
    if prep is not None:
        raw = [prep(read_image(i), read_mask(m), i) for i, m in pairs]
        images = [cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR) for img, _ in raw]
        masks = [cv2.resize(m, (size, size), interpolation=cv2.INTER_NEAREST) for _, m in raw]
        return pairs, images, masks
    
    # no preprocessing, just read and resize
    images = [cv2.resize(read_image(i), (size, size), interpolation=cv2.INTER_LINEAR) for i, _ in pairs]
    masks = [cv2.resize(read_mask(m), (size, size), interpolation=cv2.INTER_NEAREST) for _, m in pairs]
    return pairs, images, masks


# polyp = one connected region in a mask
# the polyp's mask is cropped to the bounding box
@dataclass
class Polyp:
    # One polyp = one connected region in a mask but can be more than one per image
    img: int
    x: int # bounding box
    y: int
    w: int
    h: int
    area: int # pixels
    cut: np.ndarray # its individual mask

    # bounding box in the original image
    def full_mask(self, size):
        m = np.zeros((size, size), np.uint8)
        m[self.y:self.y + self.h, self.x:self.x + self.w] = self.cut
        return m


# for each mask, find the separate polyps and return them as Polyp objects
def find_polyps(masks, min_area=30):
    # uses OpenCV's connected components to find separate polyps
    polyps = []
    for i, mask in enumerate(masks):
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        
        for k in range(1, n): # label 0 is background
            x, y, w, h, area = stats[k]
            if area >= min_area:
                cut = (labels[y:y + h, x:x + w] == k).astype(np.uint8)
                polyps.append(Polyp(i, int(x), int(y), int(w), int(h), int(area), cut))
    
    return polyps


# Dataset classes for PyTorch Lightning. The training set is augmented, the prediction set isn't
class TrainSet(Dataset):
    def __init__(self, images, masks, train_imgs, size, expand=2, paster=None, pastes=1, extra_weights=None, strengths=None, reshow_frac=0.0, extra_augs=()):
        self.images, self.masks = images, masks
        self.expand, self.paster, self.pastes, self.extra_weights = expand, paster, pastes, extra_weights
        self.ids = list(train_imgs)
        self.aug = standard_aug(size)

        # DASA (attachments/dasa.py): augmentation strength per training image, updated between rounds
        # strengths are 0.05 steps so each augmentation is only built once
        self.strengths = strengths
        self.pos = {i: n for n, i in enumerate(self.ids)}
        self.levels = {round(s, 2): standard_aug(size, s) for s in np.arange(0, 1.0001, 0.05)} if strengths is not None else None

        # hybrid - share of the extra samples re-shows images picked by extra_weights, no pasting
        # extra_augs (--quality_aug, --style fourier)
        self.reshow_frac, self.extra_augs = reshow_frac, list(extra_augs)

    def __len__(self):
        return len(self.ids) * self.expand

    def __getitem__(self, j):
        rng = np.random.default_rng(np.random.randint(2**31))
        reshow = j >= len(self.ids) and self.reshow_frac > 0 and rng.random() < self.reshow_frac # hybrid
        
        # original training image
        if j < len(self.ids): 
            i = self.ids[j]
            
        # reweighting ablation
        elif self.extra_weights is not None and (self.paster is None or reshow): 
            i = self.ids[rng.choice(len(self.ids), p=self.extra_weights / self.extra_weights.sum())]
        
        # otherwise, pick a random training image (for copy-paste augmentation)
        else:
            i = self.ids[rng.integers(len(self.ids))]
        
        # augment the image and mask, possibly with a pasted polyp
        image, mask = self.images[i], self.masks[i]
        if j >= len(self.ids) and self.paster is not None and not reshow:
            image, mask = self.paster.paste(image, mask, self.pastes, rng, skip_img=i)
        
        if self.strengths is None:
            aug = self.aug
        else:
            s = min(1.0, max(0.0, float(self.strengths[self.pos[i]])))
            aug = self.levels[round(round(s / 0.05) * 0.05, 2)]
        
        out = rgbd_aug(aug, image, mask) # = aug(image=image, mask=mask) for normal 3-channel images
        for extra in self.extra_augs:
            out = rgbd_aug(extra, out["image"], out["mask"])
            
        out = TO_TENSOR(image=out["image"], mask=out["mask"])
        return out["image"], out["mask"][None].float()


# Plain images for prediction (no augmentation)
class ImageSet(Dataset):
    def __init__(self, images, ids=None):
        self.images, self.ids = images, list(range(len(images))) if ids is None else list(ids)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, j):
        return TO_TENSOR(image=self.images[self.ids[j]])["image"]
