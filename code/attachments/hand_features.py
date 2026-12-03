# standard libraries
import cv2
import numpy as np

# my modules
from attachments.discovery import polyp_embeddings

HAND_NAMES = ["log_area", "elongation", "mean_r", "mean_g", "mean_b", "contrast", "sharpness", "center_dist"]


def hand_features(images, polyps):
    rows = []
    for p in polyps:
        img = images[p.img][..., :3]
        S = img.shape[0]
        m = p.full_mask(S).astype(bool)
        ring = cv2.dilate(m.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool) & ~m
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
        inside = gray[m].mean()
        around = gray[ring].mean() if ring.any() else inside
        cy, cx = p.y + p.h / 2, p.x + p.w / 2
        
        # features for each polyp
        rows.append([
            np.log(p.area / (S * S)),
            max(p.w, p.h) / max(1, min(p.w, p.h)),
            *(img[m].mean(0) / 255.0),
            (inside - around) / 255.0,
            np.log1p(cv2.Laplacian(gray, cv2.CV_32F)[m].var()),
            np.hypot(cy - S / 2, cx - S / 2) / S,
        ])
        
    return np.array(rows, np.float32)

# return a matrix of features for a polyp
def describe_polyps(kind, encoder, images, polyps, device):
    if kind == "model":
        return polyp_embeddings(encoder, images, polyps, device)
    
    hand = hand_features(images, polyps)
    if kind == "hand":
        return hand
    
    # combine model and hand features
    model = polyp_embeddings(encoder, images, polyps, device)
    z = lambda x: (x - x.mean(0)) / (x.std(0) + 1e-6)
    balance = np.sqrt(model.shape[1] / hand.shape[1]) # equal total weight for both blocks
    return np.concatenate([z(model), z(hand) * balance], axis=1)
