import albumentations as A
import numpy as np
from albumentations.pytorch import ToTensorV2


# ImageNet normalisation, then to tensor
_TO_TENSOR_RGB = A.Compose([A.Normalize(), ToTensorV2()])

# --depth: depth maps alongside the ImageNet RGB normalisation
_TO_TENSOR_RGBD = A.Compose([A.Normalize(mean=(0.485, 0.456, 0.406, 0.5), std=(0.229, 0.224, 0.225, 0.5)), ToTensorV2()])
TO_TENSOR = lambda **kw: (_TO_TENSOR_RGBD if kw["image"].shape[2] == 4 else _TO_TENSOR_RGB)(**kw)

# baseline standard augmentation (resize, flip, rotate, recolor) used for copy-paste augmentation
_PATCH_AUG_RGB = A.Compose([
    A.RandomScale(scale_limit=0.3, p=1.0),
    A.HorizontalFlip(p=0.5),
    A.RandomRotate90(p=1.0),
    A.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.0, p=0.5),
])


def standard_aug(size, strength=0.5):
    # flips, crops, color - applied to every training sample
    s = strength
    return A.Compose([
        A.HorizontalFlip(p=s),
        A.VerticalFlip(p=s),
        A.RandomResizedCrop(size=(size, size), scale=(max(0.1, 1 - s), 1.0), p=s),
        A.ColorJitter(brightness=0.4 * s, contrast=0.4 * s, saturation=0.4 * s, hue=0.04 * s, p=min(1.0, 1.6 * s)),
    ])

# if the image has 4 channels, the 4th is a depth map and is not recolored
def rgbd_aug(aug, image, mask):
    if image.shape[2] == 3:
        return aug(image=image, mask=mask)
    
    out = aug(image=np.ascontiguousarray(image[..., :3]), masks=[mask, np.ascontiguousarray(image[..., 3])])
    return {"image": np.concatenate([out["image"], out["masks"][1][..., None]], axis=2), "mask": out["masks"][0]}


# --paste_scale: same patch augmentation but a wider range
PATCH_AUG = lambda image, mask: rgbd_aug(_PATCH_AUG_RGB, image, mask)
_PATCH_AUGS = {}
def patch_aug(scale_limit):
    if scale_limit not in _PATCH_AUGS:
        _PATCH_AUGS[scale_limit] = A.Compose([
            A.RandomScale(scale_limit=scale_limit, p=1.0),
            A.HorizontalFlip(p=0.5),
            A.RandomRotate90(p=1.0),
            A.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.0, p=0.5),
        ])
        
    return lambda image, mask: rgbd_aug(_PATCH_AUGS[scale_limit], image, mask)
