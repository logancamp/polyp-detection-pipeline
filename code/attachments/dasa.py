# standard libraries
import cv2
import lightning as L
import numpy as np

# my modules
from baseline.model import predict

WEIGHTS = {"ambiguity": 0.35, "loss": 0.35, "rarity": 0.20, "boundary": 0.10}  # paper Eq. 9
EPS = 1e-6


def boundary_complexity(mask):
    # share of the image's pixels on the mask edge
    edge = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    return edge.mean()


# difficulty signals: ambiguity, loss, rarity, boundary complexity
def class_rarity(masks):
    q_polyp = np.mean([m.mean() for m in masks])
    freq = {0: 1 - q_polyp, 1: q_polyp}
    return np.array([np.mean([1 / (freq[c] + EPS) for c in np.unique(m)]) for m in masks])


def min_max(x):
    # scale to [0, 1] over the training images
    x = np.asarray(x, float)
    return (x - x.min()) / (x.max() - x.min() + EPS)


def difficulty(probs, masks):
    # lists in the same image order, returns signals and a difficulty score d
    p = [np.clip(pr, EPS, 1 - EPS) for pr in probs]
    signals = {
        "ambiguity": [np.mean(-(q * np.log(q) + (1 - q) * np.log(1 - q))) / np.log(2) for q in p],
        "loss": [np.mean(-(m * np.log(q) + (1 - m) * np.log(1 - q))) for q, m in zip(p, masks)],
        "rarity": class_rarity(masks),
        "boundary": [boundary_complexity(m) for m in masks],
    }
    
    # normalize each signal, combine them with the weights
    norm = {k: min_max(v) for k, v in signals.items()}
    weights = {k: w for k, w in WEIGHTS.items() if norm[k].max() > 0}  # drop signals that are constant
    total = sum(weights.values())
    d = sum(w / total * norm[k] for k, w in weights.items())
    return d, norm


# Difficulty-Aware Stochastic Augmentation
class DasaStrength(L.Callback):
    def __init__(self, images, masks, train_imgs, strengths, every=3, s_min=0.25, s_max=0.75):
        self.images, self.masks, self.train_imgs = images, masks, list(train_imgs)
        self.strengths, self.every, self.s_min, self.s_max = strengths, every, s_min, s_max
        self.strengths[:] = s_min  # every image starts at s_min (paper Algorithm 1)
        self.history = []

    def on_train_epoch_end(self, trainer, module):
        done = trainer.current_epoch + 1
        if done % self.every or done == trainer.max_epochs:
            return  # not the end of a round
        
        # equations from paper
        probs = predict(module.unet, self.images, self.train_imgs)
        d, norm = difficulty([probs[i] for i in self.train_imgs], [self.masks[i] for i in self.train_imgs])
        self.strengths[:] = self.s_min + d * (self.s_max - self.s_min)
        self.history.append({
            "epoch": done, 
            "strength_mean": float(self.strengths.mean()),
            "strength_min": float(self.strengths.min()), 
            "strength_max": float(self.strengths.max()),
            **{f"{k}_mean": float(v.mean()) for k, v in norm.items()}
        })
        
        # print the mean, min, and max of the strengths for this round
        print(f"[dasa after epoch {done}] strength mean {self.strengths.mean():.3f} "
              f"(min {self.strengths.min():.3f}, max {self.strengths.max():.3f})", flush=True)
