# Teaches the model not to depend on the color and image quality that often differs between hospitals.
import albumentations as A


def quality_aug():
    return A.Compose([
        A.Downscale(scale_range=(0.4, 0.9), p=0.3), # shrink then enlarge = lower resolution
        A.ImageCompression(quality_range=(40, 95), p=0.3),
        A.GaussianBlur(blur_limit=(3, 7), p=0.2), # out-of-focus
    ])


# Stronger color and lighting changes (--photo_aug), training only.
def photo_aug(strength=1.0, p=0.8):
    s = strength
    return A.Compose([
        A.RandomBrightnessContrast(brightness_limit=0.3 * s, contrast_limit=0.3 * s, p=p),
        A.RandomGamma(gamma_limit=(int(100 - 30 * s), int(100 + 50 * s)), p=p),
        A.HueSaturationValue(hue_shift_limit=int(8 * s), sat_shift_limit=int(40 * s), val_shift_limit=int(25 * s), p=p),
        A.RGBShift(r_shift_limit=int(20 * s), g_shift_limit=int(20 * s), b_shift_limit=int(20 * s), p=p * 0.6), # color tint
    ])
