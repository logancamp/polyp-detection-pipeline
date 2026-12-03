
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

# my modules
from attachments.hand_features import hand_features
from baseline.data import find_polyps, load_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--ruler", default="ours_s0")
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--size", type=int, default=352)
    ap.add_argument("--out", default="../analysis/aim_ruler.csv")
    a = ap.parse_args()
    
    runs = Path(a.runs)

    _, images, masks = load_split(Path(a.data_root) / "TrainDataset", a.size)
    polyps = find_polyps(masks)
    f = hand_features(images, polyps)
    
    small = f[:, 0] <= np.quantile(f[:, 0], 0.2) # columns: log_area, contrast
    faint = f[:, 5] <= np.quantile(f[:, 5], 0.2)
    
    groups = np.array(json.loads((runs / a.ruler / "split.json").read_text())["groups"])
    unusual = groups == groups.max() # DBSCAN's last group = noise = unusual
    
    print(f"{len(polyps)} training polyps; ruler groups from {a.ruler}: unusual share {unusual.mean():.3f}")

    rows = []
    for run in sorted(p for p in runs.iterdir() if (p / "history.json").exists()):
        hist = json.loads((run / "history.json").read_text())
        if not hist or "matches" not in hist[0]:
            continue
        
        train = set(json.loads((run / "split.json").read_text())["train"])
        bank = np.array([k for k, p in enumerate(polyps) if p.img in train]) # history indices aka polyp numbers
        picked = np.array([bank[i] for r in hist for m in r["matches"] for i in m], int)
        if len(picked) == 0:
            continue
        
        method, seed = run.name.rsplit("_s", 1)
        rows.append({
            "method": method, 
            "seed": int(seed), 
            "picks": len(picked),
            "in_unusual_group": unusual[picked].mean(), 
            "in_smallest_fifth": small[picked].mean(),
            "in_faintest_fifth": faint[picked].mean()
        })

    df = pd.DataFrame(rows)
    table = df.groupby("method")[["in_unusual_group", "in_smallest_fifth", "in_faintest_fifth"]].agg(["mean", "std"]).round(3)
    table.to_csv(a.out)
    print(f"population: unusual {unusual.mean():.3f}, smallest fifth 0.200, faintest fifth 0.200")
    print(table.to_string())



if __name__ == "__main__":
    main()
