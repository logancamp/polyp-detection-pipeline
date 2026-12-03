# standard libraries
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

# my modules
from baseline.data import TEST_SETS, UNSEEN


def load(runs_dir):
    # one row per method and seed: Dice per test set + the unseen average
    rows = []
    for run in sorted(Path(runs_dir).glob("*_s*")):
        if not (run / "metrics.json").exists():
            continue
        
        method, seed = run.name.rsplit("_s", 1)
        m = json.loads((run / "metrics.json").read_text())
        row = {"method": method, "seed": int(seed), **{t: m[t]["dice"] for t in TEST_SETS if t in m}}
        row["Avg unseen"] = np.mean([m[t]["dice"] for t in UNSEEN if t in m])
        rows.append(row)
        
    return pd.DataFrame(rows)


def compare(df, base, cols):
    out = []
    ref = df[df.method == base]
    for method, g in df.groupby("method"):
        if method == base:
            continue
        
        # compare methods with base
        row = {"method": method, "seeds": len(g)}
        for c in cols:
            diff = g[c].mean() - ref[c].mean()
            p = stats.ttest_ind(g[c], ref[c], equal_var=False).pvalue if len(g) > 1 and len(ref) > 1 else np.nan
            
            row[f"{c} diff"] = round(diff * 100, 2) # Dice points
            row[f"{c} p"] = round(float(p), 3)
        
        out.append(row)
    return pd.DataFrame(out).sort_values(f"{cols[0]} diff", ascending=False)


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True, help="a folder of finished run folders")
    ap.add_argument("--out", required=True, help="where significance.csv goes")
    ap.add_argument("--base", default="none", help="the method everything is compared with")
    a = ap.parse_args()

    df = load(a.runs)
    if df.empty or a.base not in set(df.method):
        raise SystemExit(f"no finished runs, or no '{a.base}' runs, in {a.runs}")
    
    cols = ["Avg unseen"] + [t for t in TEST_SETS if t in df]
    table = compare(df, a.base, cols)

    # save results
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "significance.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
