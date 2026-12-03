# standard libraries
import argparse
import json
from argparse import Namespace
from pathlib import Path
import cv2
import matplotlib
import numpy as np
import pandas as pd
import torch
from sklearn.neighbors import NearestNeighbors
import segmentation_models_pytorch as smp

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# my modules
from baseline.data import TEST_SETS, find_polyps, list_pairs, load_split, read_image, read_mask
from attachments.discovery import frozen_encoder, make_reducer, polyp_embeddings
from preprocess.frame import frame_box
from attachments.hand_features import HAND_NAMES, hand_features
from attachments.loop import polyp_dice
from baseline.model import predict
from preprocess import make_prep
from attachments.depth import depth_path
from attachments.style import FourierStyle
from preprocess.color import COLOR_NORMS, normalize_color
from preprocess.frame import crop_frame
from preprocess.quality import quality_aug

SOURCES = ["Train-Kvasir", "Train-ClinicDB"] + TEST_SETS


def train_source(path):
    # PraNet's TrainDataset mixes Kvasir (long hash names) and CVC-ClinicDB (numbered names)
    return "Train-ClinicDB" if Path(path).stem.isdigit() else "Train-Kvasir"


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# does the loop pick where it misses?
def part_a(runs_dir, out):
    rows = []
    for run in sorted(Path(runs_dir).iterdir()):
        hist, split = run / "history.json", run / "split.json"
        if not (hist.exists() and split.exists()):
            continue
        
        history = json.loads(hist.read_text())
        if not history or "pick_share_per_group" not in history[0]:
            continue
        
        # the discovery groups of all training polyps (last = DBSCAN noise)
        groups = np.array(json.loads(split.read_text())["groups"])
        n_groups = len(history[0]["pick_share_per_group"])
        population = np.bincount(groups, minlength=n_groups) / len(groups)
        key = "weak_per_group" if "weak_per_group" in history[0] else "misses_per_group"
        missed = np.sum([r[key] for r in history], axis=0).astype(float)
        picks = np.mean([r["pick_share_per_group"] for r in history], axis=0)
        variant = run.name.rsplit("_s", 1)[0]
        
        # one row per group, averaged over seeds and loop rounds
        for g in range(n_groups):
            rows.append({
                "variant": variant, 
                "run": run.name, 
                "group": g, 
                "is_last_group": g == n_groups - 1,
                "population_share": population[g], 
                "miss_share": missed[g] / max(missed.sum(), 1),
                "pick_share": picks[g]})
            
    if not rows:
        print("A: no runs with a loop history found.")
        return
    
    df = pd.DataFrame(rows)
    df.to_csv(out / "A_groups.csv", index=False)
    mean = df.groupby(["variant", "group"])[["population_share", "miss_share", "pick_share"]].mean()

    # plot the mean shares per group, one subplot per variant
    variants = list(mean.index.get_level_values(0).unique())
    fig, axes = plt.subplots(1, len(variants), figsize=(4 * len(variants), 3.2), squeeze=False)
    
    for ax, v in zip(axes[0], variants):
        mean.loc[v].plot.bar(ax=ax, rot=0, width=0.8, legend=ax is axes[0][0])
        ax.set(title=v, xlabel="group (last = noise/unusual for DBSCAN)", ylabel="share", ylim=(0, 1))
        
    save(fig, out / "A_groups.png")

    # one number per variant: how far picks are from misses (0 = picks exactly where the misses are)
    gap = df.assign(gap=(df.pick_share - df.miss_share).abs()).groupby(["variant", "run"])["gap"].sum() / 2
    gap = gap.groupby("variant").mean().rename("pick_vs_miss_distance (0 = on target, 1 = completely off)")
    mean.round(3).to_csv(out / "A_shares.csv") # polyps / misses / pastes per group
    gap.round(3).to_csv(out / "A_gap.csv") # how far picks are from misses
    

# polyps of every source
def load_sources(data_root, size):
    root, out = Path(data_root), {}
    out["Train"] = load_split(root / "TrainDataset", size)
    
    # only include test sets in the data
    for t in TEST_SETS:
        if (root / "TestDataset" / t).is_dir():
            out[t] = load_split(root / "TestDataset" / t, size)
    
    out = {s: (p, i, m, find_polyps(m)) for s, (p, i, m) in out.items()}
    pairs, _, _, polyps = out["Train"]
    train_src = np.array([train_source(pairs[p.img][0]) for p in polyps])
    return out, train_src


# where do test polyps fall?
def part_b(sources, train_src, runs_dir, out, device, pretrained=True):
    split = next((r / "split.json" for r in sorted(Path(runs_dir).iterdir()) if (r / "split.json").exists()), None)
    if split is None:
        print("B: no split.json found.")
        return {}
    
    groups = np.array(json.loads(split.read_text())["groups"]) # discovery groups of all training polyps
    enc = frozen_encoder(pretrained).to(device)
    feats = {s: polyp_embeddings(enc, imgs, pol, device) for s, (_, imgs, _, pol) in sources.items() if pol}
    
    if len(feats["Train"]) != len(groups):
        print("B: training polyp count differs from split.json (different --size or --train_subset?).")
        return {}
    
    reducer = make_reducer(20).fit(feats["Train"]) # same as discovery in main.py
    nn = NearestNeighbors(n_neighbors=2, metric="cosine").fit(reducer.transform(feats["Train"]))

    rows, outlier = [], {}
    for s, f in feats.items():
        d, idx = nn.kneighbors(reducer.transform(f))
        col = 1 if s == "Train" else 0 # training polyps skip
        near, dist = idx[:, col], d[:, col]
        src = train_src if s == "Train" else np.full(len(f), s)
        outlier[s] = dist
        rows += [{"source": a, "group": int(g), "outlierness": float(x)} for a, g, x in zip(src, groups[near], dist)]
    
    df = pd.DataFrame(rows)
    df.to_csv(out / "B_polyps.csv", index=False)
    
    # plot the group mix and outlierness
    order = [s for s in SOURCES if s in set(df.source)]
    mix = pd.crosstab(df.source, df.group, normalize="index").reindex(order)
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    mix.plot.barh(stacked=True, ax=ax[0], legend=True)
    
    # plot the outlierness per source
    ax[0].set(title="nearest training group per source (last = DBSCAN noise)", xlabel="share")
    ax[0].legend(fontsize=7, title="group")
    ax[1].boxplot([df[df.source == s].outlierness for s in order], vert=False, showfliers=False)
    ax[1].set_yticks(range(1, len(order) + 1), order)
    ax[1].set(title="outlierness: distance to the nearest training polyp", xlabel="cosine distance")
    save(fig, out / "B_hospitals.png")
        
    return outlier


# color + image statistics per source
def part_c(data_root, out):
    root, rows = Path(data_root), []
    folders = [(None, root / "TrainDataset")] + [(t, root / "TestDataset" / t) for t in TEST_SETS]
    for name, folder in folders:
        if not folder.is_dir():
            continue
        
        # compute statistics for every image in the folder
        for ip, mp in list_pairs(folder):
            img, m = read_image(ip), read_mask(mp)
            hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            x0, y0, x1, y1 = frame_box(img)
            H, W = gray.shape
            
            rows.append({
                "source": name or train_source(ip), 
                "mean_r": img[..., 0].mean(), 
                "mean_g": img[..., 1].mean(),
                "mean_b": img[..., 2].mean(), 
                "brightness": hsv[..., 2].mean(), 
                "saturation": hsv[..., 1].mean(),
                "contrast": gray.std(), 
                "frame_share": 1 - (x1 - x0) * (y1 - y0) / (H * W),
                "megapixels": H * W / 1e6, 
                "polyp_share": m.mean()})
    
    df = pd.DataFrame(rows)
    df.to_csv(out / "C_image_stats.csv", index=False)
    order = [s for s in SOURCES if s in set(df.source)]
    stats = df.groupby("source").mean().reindex(order)

    cols = list(stats.columns)
    fig, axes = plt.subplots(2, (len(cols) + 1) // 2, figsize=(16, 6))
    
    # plot each statistic as a boxplot per source
    for ax, c in zip(axes.flat, cols):
        ax.boxplot([df[df.source == s][c] for s in order], showfliers=False)
        ax.set_xticks(
            range(1, len(order) + 1), 
            [s.replace("-LaribPolypDB", "").replace("Train-", "T-") for s in order],
            rotation=45, fontsize=7)
        ax.set_title(c)
    
    # turn off any unused subplots
    for ax in list(axes.flat)[len(cols):]:
        ax.axis("off")
    
    save(fig, out / "C_image_stats.png")


# per-polyp Dice of one model
def part_d(sources, model_run, out, outlier, device):
    run = Path(model_run)
    cfg = Namespace(**json.loads((run / "config.json").read_text()))
    for k, v in {"frame_crop": False, "color_norm": "none", "depth": False, "depth_dir": None}.items():
        cfg.__dict__.setdefault(k, v) # version 1 configs have none of the v2 knobs
    
    cfg.depth_dir = cfg.depth_dir or str(Path(cfg.data_root) / "depth")
    prep = make_prep(cfg)
    
    unet = smp.Unet("resnet34", encoder_weights=None, classes=1, in_channels=4 if cfg.depth else 3)
    unet.load_state_dict(torch.load(run / "model.pt", map_location="cpu"))
    unet.to(device)

    rows = []
    for s, (pairs, images, masks, polyps) in sources.items():
        if s == "Train" or not polyps:
            continue
        
        if prep is not None: # the model expects its own preprocessing - polyps are found again on its inputs
            _, images, masks = load_split(Path(pairs[0][0]).parents[1], images[0].shape[0], prep=prep)
            polyps = find_polyps(masks)
            
        probs = predict(unet, images)
        hand = hand_features(images, polyps)
        out_s = outlier.get(s) if prep is None else None
        
        for k, p in enumerate(polyps):
            rows.append({
                "source": s, "dice": polyp_dice(probs[p.img], p), 
                **dict(zip(HAND_NAMES, hand[k])),
                "outlierness": out_s[k] if out_s is not None else np.nan})
            
    df = pd.DataFrame(rows)
    df.to_csv(out / "D_polyp_dice.csv", index=False)

    # attributes to plot against polyp Dice
    attrs = [c for c in HAND_NAMES + ["outlierness"] if df[c].notna().any()]
        
    # plot polyp Dice vs each attribute (quintiles)
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
    for ax, c in zip(axes, ["log_area", "contrast", "outlierness"]):
        if c not in attrs:
            ax.axis("off")
            continue
        
        for s, g in df.groupby("source"):
            bins = pd.qcut(g[c], 5, duplicates="drop")
            ax.plot(
                g.groupby(bins, observed=True)[c].mean(), 
                g.groupby(bins, observed=True)["dice"].mean(),
                marker="o", 
                label=s)
        
        ax.set(xlabel=c, ylabel="mean polyp Dice", title=f"Dice vs {c} (quintiles)")
    
    axes[0].legend(fontsize=7)
    save(fig, out / "D_polyp_dice.png")
    

# preprocessing preview grid
def part_e(data_root, out, seed=0):
    rng, root, picks = np.random.default_rng(seed), Path(data_root), []
    train = list_pairs(root / "TrainDataset")
    for src in SOURCES[:2]:
        cand = [p for p in train if train_source(p[0]) == src]
        if cand:
            picks.append((src, cand[rng.integers(len(cand))][0]))
    
    for t in TEST_SETS:
        if (root / "TestDataset" / t).is_dir():
            pairs = list_pairs(root / "TestDataset" / t)
            picks.append((t, pairs[rng.integers(len(pairs))][0]))

    np.random.seed(seed)
    
    style_pool = [cv2.resize(read_image(p), (256, 256)) for p, _ in train[:: max(1, len(train) // 50)]]
    fourier, quality = FourierStyle(style_pool, p=1.0), quality_aug()
    cols = ["original", "frame_crop"] + [c for c in COLOR_NORMS if c != "none"] + ["fourier", "quality_aug", "depth"]
    fig, axes = plt.subplots(len(picks), len(cols), figsize=(2 * len(cols), 2 * len(picks)), squeeze=False)
    
    # show one image per source, every preprocessing option
    for r, (src, path) in enumerate(picks):
        img = cv2.resize(read_image(path), (256, 256))
        dp = depth_path(path, data_root, root / "depth")
        
        views = {
            "original": img, 
            "frame_crop": cv2.resize(crop_frame(read_image(path))[0], (256, 256)),
            **{c: normalize_color(img, c) for c in COLOR_NORMS if c != "none"},
            "fourier": fourier(image=img)["image"],
            "quality_aug": all_on(quality, img),
            "depth": cv2.imread(str(dp), cv2.IMREAD_GRAYSCALE) if dp.exists() else None}
        
        # show the views in a grid
        for c, ax in zip(cols, axes[r]):
            v = views[c]
            if v is None:
                ax.text(0.5, 0.5, "no depth map", ha="center", va="center", fontsize=7)
            
            else:
                ax.imshow(v, cmap="gray" if v.ndim == 2 or v.shape[-1] == 1 else None)
            
            ax.set_xticks([]), ax.set_yticks([])
            
            if r == 0:
                ax.set_title(c, fontsize=8)
        
        axes[r][0].set_ylabel(src.replace("-LaribPolypDB", ""), fontsize=8)
    
    save(fig, out / "E_preprocessing_preview.png")


def all_on(compose, img):
    # apply every step of an augmentation (probabilities forced to 1) so the preview shows its effect
    for t in compose.transforms:
        p, t.p = t.p, 1.0
        img = t(image=img)["image"]
        t.p = p
        
    return img


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs", help="finished run folders (for A, and the groups for B)")
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--out", default="analysis")
    ap.add_argument("--model_run", default=None, help="a run folder with model.pt for part D, e.g. ../runs/none_s0")
    ap.add_argument("--size", type=int, default=352, help="must match the runs' --size")
    ap.add_argument("--parts", default="ABCDE")
    ap.add_argument("--no_pretrained", action="store_true", help="offline testing only (B's groups won't match the runs)")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    
    # run the requested parts
    if "A" in a.parts:
        part_a(a.runs, out)
        print("A done", flush=True)
    sources, outlier = None, {}
    
    if "B" in a.parts or "D" in a.parts:
        sources, train_src = load_sources(a.data_root, a.size)
    
    if "B" in a.parts:
        outlier = part_b(sources, train_src, a.runs, out, device, not a.no_pretrained)
        print("B done", flush=True)
    
    if "C" in a.parts:
        part_c(a.data_root, out)
        print("C done", flush=True)
    
    if "D" in a.parts and a.model_run:
        part_d(sources, a.model_run, out, outlier, device)
        print("D done", flush=True)
    
    if "E" in a.parts:
        part_e(a.data_root, out)
        print("E done", flush=True)
    
    print(f"diagnostics -> {out}")


if __name__ == "__main__":
    main()
