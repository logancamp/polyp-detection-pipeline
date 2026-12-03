# Version 2 preprocessing, switched on with --frame_crop, --color_norm and --depth.
# make_prep() builds one function that load_split (baseline/data.py) runs on every image + mask before resizing:
#   1. add the depth map as a 4th channel   (--depth, attachments/depth.py; maps made by scripts/precompute_depth.py)
#   2. crop the black frame                 (--frame_crop, preprocess/frame.py)
#   3. normalise color                     (--color_norm, preprocess/color.py)
# With every knob off it returns None, and load_split behaves exactly as in version 1.
from preprocess.color import normalize_color
from preprocess.frame import crop_frame


def make_prep(a):
    if not (a.frame_crop or a.color_norm != "none" or a.depth):
        return None

    def prep(image, mask, path):
        if a.depth:
            from attachments.depth import add_depth
            image = add_depth(image, path, a.data_root, a.depth_dir)
        if a.frame_crop:
            image, mask, _ = crop_frame(image, mask)
        image = normalize_color(image, a.color_norm)
        return image, mask

    prep.frame_crop = a.frame_crop # evaluation needs to know, to put predictions back inside the frame
    return prep
