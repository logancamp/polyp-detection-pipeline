# standard libraries
import argparse
import json
from pathlib import Path
import lightning as L
import numpy as np
import torch
from lightning.pytorch.loggers import CSVLogger
from torch.utils.data import DataLoader

# my modules
from attachments.copy_paste import CopyPaster
from attachments.dasa import DasaStrength
from attachments.discovery import dbscan_groups, frozen_encoder, holdout_split, make_reducer
from attachments.loop import MissDrivenLoop, smallest_weights
from baseline.data import TrainSet, find_polyps, load_split
from baseline.model import SegModel
from evaluation.results import evaluate

# version 2 add ons
from attachments.discovery import hdbscan_groups, kmeans_groups
from attachments.hand_features import describe_polyps
from attachments.style import FourierStyle, add_mixstyle
from evaluation.results import evaluate_heldout
from preprocess import make_prep
from preprocess.quality import quality_aug

# more add ons
from attachments.validation import leave_one_out
from preprocess.quality import photo_aug

PASTE_METHODS = ("random", "small", "hard", "ours") # these get extra samples using pasted polyps
LOOP_METHODS = ("hard", "ours", "reweight") # these are methods to re-pick polyps between epochs


def get_args():
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--method", default="ours", choices=["none", "random", "small", "hard", "ours", "reweight"])
    ap.add_argument("--search_encoder", default="updating", choices=["updating", "frozen"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    
    # baseline U-Net training
    ap.add_argument("--size", type=int, default=352)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--train_subset", type=int, default=0)
    ap.add_argument("--no_pretrained", action="store_true")
    
    # discovery
    ap.add_argument("--pca_dim", type=int, default=20)
    ap.add_argument("--min_samples", type=int, default=5)
    ap.add_argument("--val_frac", type=float, default=0.15)
    
    # consistency control
    ap.add_argument("--expand", type=int, default=2)
    ap.add_argument("--pastes", type=int, default=1)
    
    # loop
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--miss_thr", type=float, default=0.5)
    ap.add_argument("--knn", type=int, default=5)
    
    # DASA - works with any --method
    ap.add_argument("--dasa", action="store_true")
    ap.add_argument("--dasa_every", type=int, default=3)
    ap.add_argument("--dasa_smin", type=float, default=0.25)
    ap.add_argument("--dasa_smax", type=float, default=0.75)
    
    # knobs - every default reproduces base
    # targeting - from attachments/targeting.py for the picking of polyps to paste
    ap.add_argument("--miss_mode", default="threshold", choices=["threshold", "worst", "soft"])
    ap.add_argument("--worst_frac", type=float, default=0.25)
    ap.add_argument("--pick_mode", default="nn", choices=["nn", "group", "nn_in_group", "rare"])
    ap.add_argument("--random_mix", type=float, default=0.0)
    ap.add_argument("--reshow_frac", type=float, default=0.0)
    
    # discovery - from attachments/discovery.py, and attachments/hand_features.py
    ap.add_argument("--cluster", default="dbscan", choices=["dbscan", "kmeans", "hdbscan"])
    ap.add_argument("--n_clusters", type=int, default=8)
    ap.add_argument("--embed", default="model", choices=["model", "hand", "both"])
    
    # preprocessing - from preprocess/...
    ap.add_argument("--frame_crop", action="store_true")
    ap.add_argument("--color_norm", default="none", choices=["none", "gray_world", "clahe", "gray"])
    ap.add_argument("--quality_aug", action="store_true")
    
    # hospital style - from attachments/style.py - depth from attachments/depth.py
    ap.add_argument("--style", default="none", choices=["none", "fourier", "mixstyle"])
    ap.add_argument("--depth", action="store_true")
    ap.add_argument("--depth_dir", default=None)
    
    # hyperparameters - from baseline/model.py
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--dice_w", type=float, default=1.0)
    ap.add_argument("--bce_w", type=float, default=1.0)
    
    # choosing settings for a new hospital - from attachments/validation.py
    ap.add_argument("--val_source", default="none", choices=["none", "kvasir", "clinicdb"])
    
    # stronger color changes - from preprocess/quality.py
    ap.add_argument("--photo_aug", type=float, default=0.0)
    
    # pasting - from attachments/blending.py and baseline/augment.py
    ap.add_argument("--paste_blend", default="alpha", choices=["alpha", "color", "poisson"])
    ap.add_argument("--paste_scale", type=float, default=0.3)
    
    # loop fixes - from attachments/loop.py, attachments/stress.py, attachments/targeting.py
    ap.add_argument("--stress", default="none", choices=["none", "color", "style", "all"])
    ap.add_argument("--skip_hopeless", type=int, default=0)
    ap.add_argument("--focus", default="all", choices=["all", "small", "low_contrast", "small_or_low"])
    ap.add_argument("--weight_ema", type=float, default=0.0)
    
    # held-out cost
    ap.add_argument("--finetune_all", type=int, default=0)
    
    return ap.parse_args()


def main():
    # setup - args, seed, output folder, device
    a = get_args()
    L.seed_everything(a.seed, workers=True)
    
    if a.dasa and not a.tag:
        a.tag = "dasa" # keeps DASA runs from overwriting
    
    name = f"{a.method}{'_' + a.tag if a.tag else ''}_s{a.seed}"
    out = Path(a.out) / name
    out.mkdir(parents=True, exist_ok=True)
    
    (out / "config.json").write_text(json.dumps(vars(a), indent=2))
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    # data - from baseline/data.py
    a.depth_dir = a.depth_dir or str(Path(a.data_root) / "depth")
    prep = make_prep(a) # v2 preprocessing
    pairs, images, masks = load_split(Path(a.data_root) / "TrainDataset", a.size, a.train_subset, prep=prep)
    polyps = find_polyps(masks)
    print(f"{name}: {len(images)} training images, {len(polyps)} polyps, device {device}")

    # discover groups and hold out a slice from each cluster - from attachments/discovery.py
    # frozen ImageNet encoder, no run specific randomness, identical groups
    frozen = frozen_encoder(not a.no_pretrained).to(device)
    feats = describe_polyps(a.embed, frozen, images, polyps, device) # --embed
    z = make_reducer(min(a.pca_dim, feats.shape[1])).fit_transform(feats)
    
    if a.cluster == "kmeans": # --cluster
        groups, eps = kmeans_groups(z, a.n_clusters)
        
    elif a.cluster == "hdbscan":
        groups, eps = hdbscan_groups(z)
        
    else:
        groups, eps = dbscan_groups(z, a.min_samples)
        
    train_imgs, val_imgs = holdout_split(polyps, groups, len(images), a.val_frac, a.seed)
    if a.val_source != "none": # leave one training hospital out instead - from validation.py
        train_imgs, val_imgs = leave_one_out(pairs, a.val_source)
    
    print(f"step 01: group sizes {np.bincount(groups).tolist()} (last = DBSCAN noise, eps {eps:.3f})")
    print(f"step 02: {len(train_imgs)} training / {len(val_imgs)} held-out images")
    (out / "split.json").write_text(json.dumps({"train": train_imgs, "val": val_imgs, "groups": groups.tolist()}))

    # method processes
    # from attachments/copy_paste.py
    paster = CopyPaster(images, polyps, train_imgs)
    paster.blend, paster.patch_scale = a.paste_blend, a.paste_scale # --paste_blend, --paste_scale
    if a.method == "small":
        paster.set_weights(smallest_weights([p.area for p in paster.polyps]))
    
    train_set = TrainSet(
        images, 
        masks, 
        train_imgs, 
        a.size, 
        a.expand,
        pastes=a.pastes,
        paster=paster if a.method in PASTE_METHODS else None, 
        extra_weights=np.ones(len(train_imgs)) if a.method == "reweight" or (a.reshow_frac > 0 and a.method in PASTE_METHODS) else None,
        strengths=np.full(len(train_imgs), 0.5) if a.dasa else None,
        reshow_frac=a.reshow_frac if a.method in PASTE_METHODS else 0.0, # hybrid
        extra_augs=([photo_aug(a.photo_aug)] if a.photo_aug > 0 else []) 
            + ([quality_aug()] if a.quality_aug else []) 
            + ([FourierStyle([images[i] for i in train_imgs])] if a.style == "fourier" else []))
    
    # from attachments/loop.py
    loop = None
    if a.method in LOOP_METHODS:
        loop = MissDrivenLoop(a, images, polyps, groups, train_imgs, val_imgs, paster, train_set, frozen)

    # from attachments/dasa.py
    dasa = None
    if a.dasa:
        dasa = DasaStrength(images, masks, train_imgs, train_set.strengths, a.dasa_every, a.dasa_smin, a.dasa_smax)

    # train the baseline U-Net - from baseline/model.py
    # the loop runs between epochs
    loader = DataLoader(
        train_set, 
        batch_size=a.batch, 
        shuffle=True, 
        num_workers=a.workers, 
        drop_last=True,
        persistent_workers=False)
    
    # hyperparameters
    model = SegModel(
        a.lr, a.epochs, 
        not a.no_pretrained, 
        in_channels=4 if a.depth else 3,
        weight_decay=a.weight_decay, 
        dice_w=a.dice_w, 
        bce_w=a.bce_w) 
    
    if a.style == "mixstyle": # added for v2
        add_mixstyle(model.unet)
        
    trainer = L.Trainer(
        max_epochs=a.epochs, 
        accelerator="auto", 
        devices=1, 
        callbacks=[c for c in (loop, dasa) if c],
        precision="16-mixed" if device == "cuda" else "32-true",
        logger=CSVLogger(out, name="", version=""), 
        enable_checkpointing=False,
        enable_model_summary=False, 
        log_every_n_steps=10)
    
    # fit and save model and training history
    trainer.fit(model, loader)
    torch.save(model.unet.state_dict(), out / "model.pt")
    (out / "history.json").write_text(json.dumps(loop.history if loop else []))
    (out / "dasa.json").write_text(json.dumps(dasa.history if dasa else []))

    # held-out Dice - to choose settings
    model.unet.to(device)
    (out / "heldout.json").write_text(json.dumps(evaluate_heldout(model.unet, images, masks, val_imgs), indent=2))

    # --finetune_all: use the unseen hospital set to tune parameters for more epochs
    if a.finetune_all > 0:
        full_set = TrainSet(
            images, 
            masks, 
            list(range(len(images))), 
            a.size, 
            a.expand,
            extra_augs=train_set.extra_augs)
        
        model.lr, model.epochs = a.lr * 0.1, a.finetune_all
        
        L.Trainer(
            max_epochs=a.finetune_all, 
            accelerator="auto", 
            devices=1,
            precision="16-mixed" if device == "cuda" else "32-true",
            logger=False, 
            enable_checkpointing=False,
            enable_model_summary=False).fit(model, DataLoader(full_set, batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True))
        
        torch.save(model.unet.state_dict(), out / "model.pt")

    # metrics - Dice and IoU on the 5 test sets - from evaluation/results.py
    model.unet.to(device)
    (out / "metrics.json").write_text(json.dumps(evaluate(model.unet, a.data_root, a.size, prep=prep), indent=2))
    print(f"done -> {out}")


if __name__ == "__main__":
    main()
