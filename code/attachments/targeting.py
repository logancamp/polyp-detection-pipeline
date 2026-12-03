import numpy as np
from sklearn.neighbors import NearestNeighbors

# my modules
from attachments.hand_features import hand_features


def select_weak(dice, mode, thr, frac):
    # boolean mask over held-out polyps based on dice scores
    if mode == "threshold":
        return dice < thr
    
    if mode == "soft": # worst frac of polyps, but not a hard cutoff
        return np.ones(len(dice), bool)
    
    return dice <= np.quantile(dice, frac) # worst


def focus_mask(mode, images, polyps):
    # --focus: which held-out polyps may be targeted (None = all): the smaller half, the lower-contrast half, or either
    if mode == "all":
        return None
    
    f = hand_features(images, polyps)
    small, low = f[:, 0] <= np.median(f[:, 0]), f[:, 5] <= np.median(f[:, 5]) # columns: log_area, contrast
    
    return {"small": small, "low_contrast": low, "small_or_low": small | low}[mode]


def pick_weights(mode, z_train, z_weak, weak_dice, train_groups, weak_groups, k):
    # one weight per training polyp
    n = len(z_train)
    if mode == "rare":
        dist, _ = NearestNeighbors(n_neighbors=min(k + 1, n)).fit(z_train).kneighbors(z_train)
        return dist[:, 1:].mean(1), [] # mean distance to the k nn on training polyps
    
    if len(z_weak) == 0:
        return np.ones(n), [] # no held-out polyps to target, uniform weights

    w, matches = np.zeros(n), []
    for zw, d, g in zip(z_weak, weak_dice, weak_groups):
        pool = np.arange(n) if mode == "nn" else np.where(train_groups == g)[0]
        if len(pool) == 0: # no training polyp in that group: fall back to all
            pool = np.arange(n)
        
        # pick the k nn or all in the group
        if mode == "group":
            chosen = pool
        
        else: # nn or nn_in_group
            nn = NearestNeighbors(n_neighbors=min(k, len(pool)), metric="cosine").fit(z_train[pool])
            chosen = pool[nn.kneighbors(zw[None])[1][0]]
        
        w[chosen] += (1.0 - d) / (len(chosen) if mode == "group" else 1)
        matches.append(chosen[:k].tolist())
    return w, matches


def mix_random(w, r):
    if r <= 0:
        return w
    
    # blend with uniform weights
    w = np.asarray(w, float)
    w = w / w.sum() if w.sum() > 0 else np.full(len(w), 1.0 / len(w))
    return (1 - r) * w + r / len(w)


def reshow_image_weights(w, polyps, bank_rows, train_imgs, n_images):
    # summed weight of the picked polyps
    per_img = np.zeros(n_images)
    np.add.at(per_img, [polyps[k].img for k in bank_rows], w)
    img_w = per_img[train_imgs]
    return img_w if img_w.sum() > 0 else np.ones(len(train_imgs))
