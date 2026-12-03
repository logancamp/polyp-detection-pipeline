# standard libraries
import argparse
import json
import matplotlib
import pandas as pd
import segmentation_models_pytorch as smp
from preprocess.frame import frame_box
import torch
import torch.nn.functional as F
from pathlib import Path

# draw to files, no screen needed (works on the HPC)
matplotlib.use("Agg") 
import matplotlib.pyplot as plt

# my modules
from baseline.data import SEEN, TEST_SETS, UNSEEN, load_split, read_image, read_mask
from baseline.model import predict

NAMES = {
    "none": "Standard augmentation",
    "random": "Random copy-paste",
    "small": "Hand-picked rule (small polyps)",
    "hard": "Hardest-polyp pasting (DASA-style)",
    "ours": "Ours: miss-driven NN pasting",
    "reweight": "Ablation 1: reweighting, no pasting",
    "ours_frozen": "Ablation 2: frozen search encoder",
    "none_dasa": "DASA: standard aug + per-image strength",
    "ours_dasa": "Ablation 3: ours + DASA",
}

# PraNet's published results (Fan et al., MICCAI 2020, Table 1) for reference
PRANET = {
    "dice": {
        "Kvasir": 0.898, 
        "CVC-ClinicDB": 0.899, 
        "CVC-ColonDB": 0.709, 
        "CVC-300": 0.871,
        "ETIS-LaribPolypDB": 0.628},
    
    "iou": {
        "Kvasir": 0.840, 
        "CVC-ClinicDB": 0.849, 
        "CVC-ColonDB": 0.640, 
        "CVC-300": 0.797,
        "ETIS-LaribPolypDB": 0.567}
    }


def evaluate(unet, data_root, size, prep=None):
    # Dice & IoU on each test set
    # Predictions are resized back to each the original before scoring (PraNet's does this)
    # Scored per image, then average over images
    results = {}
    for name in TEST_SETS:
        folder = Path(data_root) / "TestDataset" / name
        
        if not folder.is_dir():
            print(f"(test set {name} not found, skipped)")
            continue
        
        pairs, images, _ = load_split(folder, size, prep=prep)
        probs = predict(unet, images)
        
        # score each image, then average
        stats = []
        for i, (_, mask_path) in enumerate(pairs):
            gt = torch.from_numpy(read_mask(mask_path))[None, None].long()
            p = F.interpolate(torch.from_numpy(probs[i])[None, None], size=gt.shape[-2:], mode="bilinear")
            
            if prep is not None and prep.frame_crop: # v2: prediction on only the inside of the frame
                p = uncrop(probs[i], read_image(pairs[i][0]), gt.shape[-2:])
            stats.append(smp.metrics.get_stats(p, gt, mode="binary", threshold=0.5))
        
        # average over images
        tp, fp, fn, tn = (torch.cat(s) for s in zip(*stats))
        results[name] = {
            "dice": smp.metrics.f1_score(tp, fp, fn, tn, reduction="micro-imagewise").item(),
            "iou": smp.metrics.iou_score(tp, fp, fn, tn, reduction="micro-imagewise").item()}
        
        print(f"TEST {name:18s} Dice {results[name]['dice']:.3f}  IoU {results[name]['iou']:.3f}", flush=True)
    return results


def uncrop(prob, original_image, full_shape):
    # resize a prediction made on the cropped image back into its place in the full image
    x0, y0, x1, y1 = frame_box(original_image)
    inner = F.interpolate(torch.from_numpy(prob)[None, None], size=(y1 - y0, x1 - x0), mode="bilinear")
    full = torch.zeros((1, 1) + tuple(full_shape))
    full[..., y0:y1, x0:x1] = inner
    return full


def evaluate_heldout(unet, images, masks, ids):
    # Dice & IoU on the held-out images - used to pick settings
    probs = predict(unet, images, ids)
    stats = [smp.metrics.get_stats(torch.from_numpy(probs[i])[None, None], 
        torch.from_numpy(masks[i])[None, None].long(),
        mode="binary", 
        threshold=0.5) for i in ids]
    
    # average over images
    tp, fp, fn, tn = (torch.cat(s) for s in zip(*stats))
    out = {"dice": smp.metrics.f1_score(tp, fp, fn, tn, reduction="micro-imagewise").item(),
           "iou": smp.metrics.iou_score(tp, fp, fn, tn, reduction="micro-imagewise").item()}
    
    print(f"HELD-OUT Dice {out['dice']:.3f}  IoU {out['iou']:.3f}", flush=True)
    return out


def load_runs(runs_dir):
    # One row per (run, test set) for scores, and one row per (run, loop round) for the loop history.
    scores, rounds = [], []
    for run in sorted(Path(runs_dir).iterdir()):
        if not (run / "metrics.json").exists():
            continue  # unfinished run
        
        # parse run name
        variant, seed = run.name.rsplit("_s", 1)
        for test_set, m in json.loads((run / "metrics.json").read_text()).items():
            scores.append({
                "variant": variant, 
                "seed": int(seed), 
                "test_set": test_set, 
                **m})
            
        # parse loop history
        for r in json.loads((run / "history.json").read_text()):
            rounds.append({
                "variant": variant, 
                "seed": int(seed), 
                "epoch": r["epoch"],
                "miss_rate": r["misses"] / r["n"]})
            
    return pd.DataFrame(scores), pd.DataFrame(rounds)


def table(scores, metric):
    # Rows = methods, columns = test sets + averages, cells = mean plus or minus std over seeds
    wide = scores.pivot_table(index=["variant", "seed"], columns="test_set", values=metric)
    wide["Avg seen"], wide["Avg unseen"] = wide[SEEN].mean(axis=1), wide[UNSEEN].mean(axis=1)
    
    # only include columns that exist in the data
    cols = [c for c in TEST_SETS + ["Avg seen", "Avg unseen"] if c in wide]
    mean, std = wide.groupby("variant")[cols].mean(), wide.groupby("variant")[cols].std().fillna(0)
    order = [v for v in NAMES if v in mean.index] + [v for v in mean.index if v not in NAMES]
    fmt = "{:.3f}".format
    
    out = mean.loc[order].map(fmt) + " ± " + std.loc[order].map(fmt)
    out.index = [NAMES.get(v, v) for v in order]
    
    # add PraNet's published results for reference
    ref = pd.Series(PRANET[metric])
    ref["Avg seen"], ref["Avg unseen"] = ref[SEEN].mean(), ref[UNSEEN].mean()
    
    out.loc["PraNet (published, reference)"] = ref[cols].map(fmt)
    return out


def report(runs_dir, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    
    # load all finished runs, or exit if none
    scores, rounds = load_runs(runs_dir)
    if scores.empty:
        raise SystemExit(f"no finished runs in {runs_dir}")

    # results tables: mean +- std over seeds, one CSV per metric
    for metric in ["dice", "iou"]:
        table(scores, metric).to_csv(out / f"{metric}_table.csv")

    # bar chart: mean Dice per test set, error bar = std over seeds, PraNet dashed
    by = scores.groupby(["test_set", "variant"])["dice"]
    
    mean, std = by.mean().unstack(), by.std().unstack().fillna(0)
    sets = [t for t in TEST_SETS if t in mean.index]
    order = [v for v in NAMES if v in mean.columns]
    
    # plot with PraNet's published results as dashed lines
    ax = mean.loc[sets, order].rename(columns=NAMES).plot.bar(
        yerr=std.loc[sets, order].values.T, 
        capsize=2,
        figsize=(11, 4.5), 
        rot=0, 
        width=0.85)
    
    for i, t in enumerate(sets):
        ax.hlines(
            PRANET["dice"][t], 
            i - 0.45, 
            i + 0.45, 
            colors="k", 
            linestyles="dashed",
            label="PraNet (published)" if i == 0 else None)
        
    # add average seen/unseen bars
    ax.set(ylabel="mean Dice", xlabel="", ylim=(0, 1), title="Dice per test set (mean ± std over seeds)")
    ax.legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.07))  # below the bars
    plt.tight_layout()
    plt.savefig(out / "dice_per_testset.png", dpi=160)
    plt.close()

    # loop plot: share of held-out polyps missed at each loop round
    if not rounds.empty:
        curve = rounds.groupby(["epoch", "variant"])["miss_rate"].mean().unstack().rename(columns=NAMES)
        ax = curve.plot(marker="o", figsize=(6, 3.5))
        ax.set(xlabel="epoch", ylabel="held-out miss rate", title="Held-out misses at each loop round")
        plt.tight_layout()
        plt.savefig(out / "loop_misses.png", dpi=160)
        plt.close()
    
    print(f"wrote {out}/dice_table.csv, {out}/iou_table.csv and plots")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    
    report(a.runs, a.out)
