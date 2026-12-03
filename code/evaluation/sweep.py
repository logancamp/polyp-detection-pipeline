import itertools
import json
import re
from pathlib import Path
import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_sweep(path):
    spec = json.loads(Path(path).read_text())
    spec.setdefault("bases", {"": []})
    spec.setdefault("fixed", [])
    
    if "grid" not in spec and "variants" not in spec:
        spec["variants"] = {"default": []}
    return spec


def _short(flag, value):
    # changes name for folder names
    key = flag.lstrip("-")
    text = "" if value is True else str(value)
    return re.sub(r"[^A-Za-z0-9._]+", "", key + text)


def settings(spec):
    # compile settings to use in sweeps
    out = []
    if "grid" in spec:
        keys = list(spec["grid"])
        for combo in itertools.product(*(spec["grid"][k] for k in keys)):
            flags, name = [], []
            for k, v in zip(keys, combo):
                if v is False: # any switch that is not used
                    name.append(_short(k, "off"))
                    continue
                
                flags += [k] if v is True else [k, str(v)]
                name.append(_short(k, v))
                
            out.append(("_".join(name), flags))
            
    for name, flags in spec.get("variants", {}).items():
        out.append((name, list(flags)))
        
    return out


def planned_runs(spec, sweep_name):
    runs = []
    for base, base_flags in spec["bases"].items():
        for setting, flags in settings(spec):
            all_flags = base_flags + spec["fixed"] + flags
            method = all_flags[all_flags.index("--method") + 1] if "--method" in all_flags else "ours" # main.py's default
            tag = f"{sweep_name}-{base or method}-{setting}"
            runs.append((f"{method}_{tag}", all_flags + ["--tag", tag]))
            
    return runs


def flags_label(flags):
    # short label for a list of flags, for folder names
    parts, i = [], 0
    while i < len(flags):
        if i + 1 < len(flags) and not flags[i + 1].startswith("--"):
            parts.append(_short(flags[i], flags[i + 1]))
            i += 2
            
        else:
            parts.append(_short(flags[i], True))
            i += 1
        
    return "_".join(p.replace("-", "") for p in parts) or "default"


def best_flags(res, spec, base):
    # flags of the best setting (highest Dice)
    best = res[res["base"] == base].iloc[0]["setting"]
    return dict(settings(spec))[best], best


def summarize(runs_dir, spec, sweep_name, out_dir, note=""):
    # one row per: held-out Dice/IoU, mean and std over seeds
    rows = []
    for run in sorted(Path(runs_dir).iterdir()):
        if not (run / "heldout.json").exists():
            continue
        
        cfg = json.loads((run / "config.json").read_text())
        if not cfg.get("tag", "").startswith(sweep_name + "-"):
            continue
        
        h = json.loads((run / "heldout.json").read_text())
        base, setting = cfg["tag"][len(sweep_name) + 1:].split("-", 1)
        rows.append({"base": base, "setting": setting, "seed": cfg["seed"], **h})
        
    if not rows:
        print(f"no finished runs for sweep {sweep_name} in {runs_dir}")
        return None

    df = pd.DataFrame(rows)
    g = df.groupby(["base", "setting"])
    res = g[["dice", "iou"]].mean().add_prefix("heldout_")
    res["dice_std"] = g["dice"].std().fillna(0)
    res["seeds"] = g["seed"].nunique()
    res = res.sort_values("heldout_dice", ascending=False).reset_index()
    
    if "none" in set(res["base"]):
        ref = res[res["base"] == "none"].set_index("setting")["heldout_dice"]
        res["gain_vs_none"] = res["heldout_dice"] - res["setting"].map(ref)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "sweep_results.csv", index=False)

    # curve when exactly one numeric knob is varied
    grid = spec.get("grid", {})
    if len(grid) == 1:
        flag, values = next(iter(grid.items()))
        
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
            df["x"] = df["setting"].map({_short(flag, v): float(v) for v in values})
            curve = df.groupby(["x", "base"])["dice"].agg(["mean", "std"]).reset_index()
            _, ax = plt.subplots(figsize=(6, 3.5))
            
            for m, c in curve.groupby("base"):
                ax.errorbar(c["x"], c["mean"], yerr=c["std"].fillna(0), marker="o", capsize=3, label=m)
                
            ax.set(xlabel=flag.lstrip("-"), ylabel="held-out Dice", title=f"Sweep {sweep_name}")
            ax.legend()
            
            plt.tight_layout()
            plt.savefig(out / "curve.png", dpi=160)
            plt.close()
            
    print(f"sweep results -> {out}/sweep_results.csv")
    return res
