# Black-frame cropping (--frame_crop).
# This finds the bright area and crops the image to the bounding box around it.
import cv2
import numpy as np


def frame_box(image, thresh=20):
    # (x0, y0, x1, y1) of the area inside the black frame
    gray = cv2.cvtColor(image[..., :3], cv2.COLOR_RGB2GRAY)
    bright = (gray > thresh).astype(np.uint8)
    
    n, _, stats, _ = cv2.connectedComponentsWithStats(bright, connectivity=8)
    H, W = gray.shape
    if n <= 1:
        return 0, 0, W, H

    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    
    x, y, w, h = stats[k, :4]
    if w * h < 0.25 * H * W: # too small, don't crop
        return 0, 0, W, H
    
    return int(x), int(y), int(x + w), int(y + h)


def crop_frame(image, mask=None):
    # crop image and mask to remove the black frame 
    x0, y0, x1, y1 = frame_box(image)
    image = image[y0:y1, x0:x1]
    
    if mask is not None:
        mask = mask[y0:y1, x0:x1]
        
    return image, mask, (x0, y0, x1, y1)
