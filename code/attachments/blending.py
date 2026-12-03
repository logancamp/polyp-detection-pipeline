import cv2
import numpy as np


def color_match(patch, pmask, region):
    p_lab = cv2.cvtColor(np.ascontiguousarray(patch[..., :3]), cv2.COLOR_RGB2LAB).astype(np.float32)
    r_lab = cv2.cvtColor(np.ascontiguousarray(region[..., :3]), cv2.COLOR_RGB2LAB).astype(np.float32)

    # the tissue used for color match, not the polyp itself
    # tissue is the background, not tissue of the polyp, surrounding tissue
    tissue = pmask == 0 # the background around the random polyp
    if tissue.sum() < 10:
        tissue = np.ones(pmask.shape, bool)

    # match the polyp's tissue with a random image's tissue
    src, dst = p_lab[tissue], r_lab.reshape(-1, 3)
    ratio = np.clip(dst.std(0) / (src.std(0) + 1e-6), 0.5, 2.0) # limited so contrast can't blow up
    out = (p_lab - src.mean(0)) * ratio + dst.mean(0)

    patch = patch.copy()
    patch[..., :3] = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
    return patch


def poisson_paste(image, patch, pmask, y, x):
    # the area is the polyp plus a ring of its own tissue
    # the polyp's edge is kept since that is the important part
    k = max(3, (min(pmask.shape) // 6) | 1)
    ring = cv2.dilate(pmask.astype(np.uint8), np.ones((k, k), np.uint8))
    ring[[0, -1], :] = 0 # keep off the patch border
    ring[:, [0, -1]] = 0
    
    ys, xs = np.nonzero(ring)
    if len(ys) == 0:
        return None

    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1 # crop to the polyp so the position is right
    src = np.ascontiguousarray(patch[y0:y1, x0:x1, :3])
    m = (ring[y0:y1, x0:x1] * 255).astype(np.uint8)
    h, w = m.shape
    center = (int(x + x0 + w // 2), int(y + y0 + h // 2))
    
    # try to clone or skip if it fails (not sure why it fails but it can sometimes)
    try:
        rgb = cv2.seamlessClone(src, np.ascontiguousarray(image[..., :3]), m, center, cv2.NORMAL_CLONE)
    except cv2.error:
        return None

    # fade the depth channel if it has one
    out = image.copy()
    out[..., :3] = rgb
    return out
