# standard library
import cv2
import numpy as np

# my modules
from baseline.augment import PATCH_AUG
from attachments.blending import color_match, poisson_paste # --paste_blend
from baseline.augment import patch_aug # --paste_scale


class CopyPaster:
    # Holds a cut-out of every TRAINING polyp and one weight per polyp.
    def __init__(self, images, polyps, train_imgs, pad=0.15):
        train_imgs = set(train_imgs)
        self.polyps = [p for p in polyps if p.img in train_imgs]
        
        # patch + mask, with a little bit of the background around the polyp for blending with the new image
        self.cutouts = []
        for p in self.polyps: 
            S = images[p.img].shape[0]
            px, py = int(p.w * pad), int(p.h * pad)
            x0, y0, x1, y1 = max(0, p.x - px), max(0, p.y - py), min(S, p.x + p.w + px), min(S, p.y + p.h + py)
            self.cutouts.append((images[p.img][y0:y1, x0:x1].copy(), p.full_mask(S)[y0:y1, x0:x1]))
        
        self.weights = np.full(len(self.polyps), 1.0 / len(self.polyps)) # start: random copy-paste

    def set_weights(self, w):
        # how each method chooses polyps
        w = np.clip(np.asarray(w, float), 0, None)
        self.weights = w / w.sum() if w.sum() > 0 else np.full(len(w), 1.0 / len(w))

    def paste(self, image, mask, n, rng, skip_img=-1):
        # pastes n polyps into a copy of (image, mask)
        # only pasted where they don't overlap existing polyps
        image, mask = image.copy(), mask.copy()
        S = image.shape[0]
        placed = 0
        for _ in range(5 * n): # try a few times in case a polyp doesn't fit anywhere
            if placed == n:
                break
            
            k = rng.choice(len(self.polyps), p=self.weights)
            
            if self.polyps[k].img == skip_img: # no pasting into a polyp's own image
                continue
            
            scale = getattr(self, "patch_scale", 0.3) # --paste_scale (0.3 = PATCH_AUG)
            out = (PATCH_AUG if scale == 0.3 else patch_aug(scale))(image=self.cutouts[k][0], mask=self.cutouts[k][1]) # resize, flip, rotate, recolor
            patch, pmask = out["image"], out["mask"]
            
            h, w = pmask.shape
            if h >= S or w >= S: # check if the polyp is too big to fit in the image
                continue
            
            # attempts to add to random spots until one doesn't overlap a polyp
            for _ in range(20): 
                y, x = rng.integers(0, S - h), rng.integers(0, S - w)
                if not (mask[y:y + h, x:x + w] & pmask).any():
                    break
                
            else:
                continue
            
            # cut-out's mask is blurred to fade it into the random image's background
            k_size = max(3, (min(h, w) // 8) | 1)  # blur width scales with the polyp; must be odd
            alpha = cv2.GaussianBlur(pmask.astype(np.float32), (k_size, k_size), 0)[..., None]
            region = image[y:y + h, x:x + w]
            
            # --paste_blend: match the cut-out's color to its new spot
            blend = getattr(self, "blend", "alpha")
            if blend == "color":
                patch = color_match(patch, pmask, region)
                
            # or clone it (attachments/blending.py)
            cloned = poisson_paste(image, patch, pmask, y, x) if blend == "poisson" else None
            if cloned is not None:
                if image.shape[2] == 4: # a depth channel is still faded in
                    cloned[y:y + h, x:x + w, 3] = (alpha[..., 0] * patch[..., 3] + (1 - alpha[..., 0]) * region[..., 3]).astype(np.uint8)
                image = cloned
                
            else:
                image[y:y + h, x:x + w] = (alpha * patch + (1 - alpha) * region).astype(np.uint8)
            
            mask[y:y + h, x:x + w] |= pmask
            placed += 1
            
        return image, mask
