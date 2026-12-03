# standard libraries
import argparse
import json
import shutil
import subprocess
import sys
import time
import gdown
import zipfile
from pathlib import Path

# my modules
from evaluation.sweep import flags_label, load_sweep, planned_runs, summarize, best_flags
from baseline.data import TEST_SETS, list_pairs

VARIANTS = [
    ("none", ["--method", "none"]), # Baseline: standard augmentation
    ("random", ["--method", "random"]), # Baseline: random copy-paste only
    ("small", ["--method", "small"]), # Baseline: hand-picked rule
    ("hard", ["--method", "hard"]), # Baseline: hardest-polyp (DASA-style)
    ("ours", ["--method", "ours"]), # My method
    ("reweight", ["--method", "reweight"]), # Reweight vs pasting
    ("ours_frozen", ["--method", "ours", "--search_encoder", "frozen", "--tag", "frozen"]), # Frozen encoder
    ("none_dasa", ["--method", "none", "--dasa", "--tag", "dasa"]), # DASA alone
    ("ours_dasa", ["--method", "ours", "--dasa", "--tag", "dasa"]), # Mine with DASA
    
    # more variations with V2, just a bunch of parameter options
    ("ours_v2a", ["--method", "ours", "--pick_mode", "rare", "--tag", "v2a"]),
    ("ours_v2b", ["--method", "ours", "--miss_mode", "worst", "--pick_mode", "nn_in_group", "--tag", "v2b"]),
    ("ours_v2c", ["--method", "ours", "--cluster", "kmeans", "--embed", "both", "--tag", "v2c"]),
    ("reweight_v2c", ["--method", "reweight", "--cluster", "kmeans", "--embed", "both", "--tag", "v2c"]),
    ("none_gw", ["--method", "none", "--color_norm", "gray_world", "--tag", "gw"]),
    ("none_photo", ["--method", "none", "--photo_aug", "1.5", "--tag", "photo"]),
    ("random_poisson", ["--method", "random", "--paste_blend", "poisson", "--tag", "poisson"]),
    ("ours_best", ["--method", "ours", "--cluster", "kmeans", "--embed", "both", "--paste_blend", "poisson", "--focus", "small", "--photo_aug", "1.5", "--tag", "best"]),
    ("ours_best_nopois", ["--method", "ours", "--cluster", "kmeans", "--embed", "both", "--focus", "small", "--photo_aug", "1.5", "--tag", "best_nopois"]),
    ("ours_best_nofocus", ["--method", "ours", "--cluster", "kmeans", "--embed", "both", "--paste_blend", "poisson", "--photo_aug", "1.5", "--tag", "best_nofocus"]),
    ("ours_best_nophoto", ["--method", "ours", "--cluster", "kmeans", "--embed", "both", "--paste_blend", "poisson", "--focus", "small", "--tag", "best_nophoto"]),
    ("reweight_best", ["--method", "reweight", "--cluster", "kmeans", "--embed", "both", "--focus", "small", "--photo_aug", "1.5", "--tag", "best"]),
    ("none_photo_ft", ["--method", "none", "--photo_aug", "1.5", "--finetune_all", "3", "--tag", "photo_ft"]),
    ("ours_best_ft", ["--method", "ours", "--cluster", "kmeans", "--embed", "both", "--paste_blend", "poisson", "--focus", "small", "--photo_aug", "1.5", "--finetune_all", "3", "--tag", "best_ft"]),
]

# PraNet's Google Drive files for data
DATA_IDS = {"TrainDataset": "1YiGHLw4iTvKdvbT6MgwO9zcCv8zJ_Bnb", "TestDataset": "1Y2z7FD5p5y31vkZwQQomXFRB0HutHyao"}

# tiny settings for --test: 3 epochs, small images, loop + DASA every epoch, no data workers (Mac-safe)
TEST_SETTINGS = [
    "--epochs", "3", 
    "--warmup", "1", 
    "--every", "1", 
    "--dasa_every", "1",
    "--size", "96", 
    "--batch", "8", 
    "--workers", "0"]

# added for v2: flags don't change results, left out of folder labels too
NOT_SETTINGS = {"--workers"}

# --test --all_knobs adds these mock runs
ALL_KNOBS = [
    ("ours_v2all", [
        "--method", "ours", 
        "--miss_mode", "worst", 
        "--pick_mode", "nn_in_group", 
        "--random_mix", "0.25",
        "--reshow_frac", "0.5", 
        "--cluster", "kmeans", 
        "--n_clusters", "3", 
        "--embed", "both", 
        "--frame_crop",
        "--color_norm", "clahe", 
        "--quality_aug", 
        "--style", "fourier", 
        "--depth", 
        "--weight_decay", "1e-3",
        "--dice_w", "0.5", 
        "--tag", "v2all"]),
    
    ("ours_kb", [
        "--method", "ours", 
        "--pick_mode", "rare", 
        "--cluster", "hdbscan", 
        "--embed", "hand",
        "--color_norm", "gray_world", 
        "--style", "mixstyle", 
        "--dasa", 
        "--tag", "kb"]),
    
    ("ours_kc", [
        "--method", "ours", 
        "--miss_mode", "worst", 
        "--pick_mode", "group", 
        "--color_norm", "gray", 
        "--tag", "kc"]),
    
    ("reweight_v2d", [
        "--method", "reweight", 
        "--miss_mode", "worst", 
        "--pick_mode", "group", 
        "--random_mix", "0.5", 
        "--tag", "v2d"]),
    
    ("ours_kn", [
        "--method", "ours", 
        "--miss_mode", "soft", 
        "--stress", "all", 
        "--skip_hopeless", "2", 
        "--focus", "small_or_low", 
        "--weight_ema", "0.5", 
        "--photo_aug", "1", 
        "--paste_blend", "poisson", 
        "--paste_scale", "0.7", 
        "--finetune_all", "1", 
        "--tag", "kn"]),
    
    ("random_kp", [
        "--method", "random", 
        "--paste_blend", "color", 
        "--tag", "kp"]),
]


def get_data(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    
    for name, file_id in DATA_IDS.items():
        folder = root / name
        if folder.is_dir() and any(folder.iterdir()):
            print(f"data: {folder} already there, skipping download", flush=True)
            continue
        print(f"data: downloading {name} ...", flush=True)
        
        zip_path = root / f"{name}.zip"
        gdown.download(id=file_id, output=str(zip_path), quiet=False)
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(folder) # unzip inside data/<name>/
        
        zip_path.unlink()
        shutil.rmtree(folder / "__MACOSX", ignore_errors=True) # Mac clutter inside PraNet's zips
        nested = folder / name
        
        if nested.is_dir(): # the zip had its own <name>/ folder inside then move the contents a level up
            for item in nested.iterdir():
                shutil.move(str(item), str(folder / item.name))
            nested.rmdir()

    # show data found, used to check layout
    print(f"data: TrainDataset has {len(list_pairs(root / 'TrainDataset'))} image/mask pairs (expect 1450)")
    for t in TEST_SETS:
        print(f"data: TestDataset/{t} has {len(list_pairs(root / 'TestDataset' / t))} pairs")
        

def check(run):
    # returns the list of problems to make sure I didn't miss something
    need = ["config.json", "split.json", "metrics.csv", "history.json", "dasa.json", "metrics.json", "heldout.json"] # model.pt may be pruned (--keep_models)
    problems = [f"missing {f}" for f in need if not (run / f).exists()]
    
    if (run / "metrics.json").exists():
        metrics = json.loads((run / "metrics.json").read_text())
        if len(metrics) != 5 or not all(0 <= m["dice"] <= 1 and 0 <= m["iou"] <= 1 for m in metrics.values()):
            problems.append(f"metrics.json has {len(metrics)} test sets (want 5, Dice/IoU in 0-1)")
    
    if run.name.split("_")[0] in ("hard", "ours", "reweight") and (run / "history.json").exists():
        if not json.loads((run / "history.json").read_text()):
            problems.append("history.json empty but this method has the loop")
    
    if "dasa" in run.name and (run / "dasa.json").exists():
        if not json.loads((run / "dasa.json").read_text()):
            problems.append("dasa.json empty but --dasa was on")
    
    return problems


def label_flags(flags):
    # drop flagged options
    out, i = [], 0
    while i < len(flags):
        has_value = i + 1 < len(flags) and not flags[i + 1].startswith("--")
        
        if flags[i] not in NOT_SETTINGS:
            out += flags[i:i + 2] if has_value else flags[i:i + 1]
            
        i += 2 if has_value else 1
    return out


def write_settings(folder, **info):
    # for v2, settings.json added so each has what made it
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    info.update(command="python " + " ".join(sys.argv), date=time.strftime("%Y-%m-%d %H:%M"))
    (folder / "settings.json").write_text(json.dumps(info, indent=2))


def prune_models(out, keep):
    # in case I need to rerun something I was saving all but needed to free space
    if keep == "all":
        return
    
    # keep best instead
    best = {}
    for run in Path(out).iterdir():
        if (run / "model.pt").exists() and (run / "heldout.json").exists(): # finished runs only
            key = "all" if keep == "best" else run.name.rsplit("_s", 1)[0]
            dice = json.loads((run / "heldout.json").read_text())["dice"]
            
            if key not in best or dice > best[key][0]:
                best[key] = (dice, run)
    
    winners = {run for _, run in best.values()}
    for run in Path(out).iterdir():
        if run not in winners and (run / "heldout.json").exists():
            (run / "model.pt").unlink(missing_ok=True)
            

def run_variants(variants, seeds, out, a, extra, shard):
    # every variant for every seed and returns failed runs
    jobs = [(seed, name, flags) for seed in seeds for name, flags in variants]
    k, n = shard
    
    failed = []
    for seed, name, flags in jobs[k::n]:
        run = Path(out) / f"{name}_s{seed}"
        
        if (run / "metrics.json").exists():
            print(f"skip {run.name} (done)", flush=True)
            continue
        
        print(f"\n=== {run.name} ===", flush=True)
        
        (run / "FAILED").unlink(missing_ok=True)
        
        cmd = [sys.executable, "main.py", "--data_root", a.data_root, "--out", str(out), "--seed", str(seed)]
        if subprocess.run(cmd + flags + extra).returncode != 0:
            failed.append(run.name) # keep going with the next run
            run.mkdir(parents=True, exist_ok=True)
            (run / "FAILED").write_text("main.py exited with an error, rerun the same command to retry\n")
        
        prune_models(out, a.keep_models)
    prune_models(out, a.keep_models)
    return failed, [Path(out) / f"{name}_s{seed}" for seed, name, _ in jobs]


def wait_for(runs, poll=60):
    # --shard waits until the other jobs end
    while True:
        left = [r for r in runs if not (r / "heldout.json").exists() and not (r / "FAILED").exists()]
        if not left:
            return
        
        print(f"waiting for {len(left)} runs from the other shard(s), e.g. {left[0].name}", flush=True)
        time.sleep(poll)


def run_sweep(path, a, every, to_main, shard, root_runs, root_results, wait=False, extra_fixed=()):
    # one sweep file - runs in <runs>/<version>/sweep_<name>/<label>/
    spec, sweep_name = load_sweep(path), Path(path).stem
    spec["fixed"] = spec["fixed"] + list(extra_fixed)
    
    label = flags_label(every + list(extra_fixed))
    out = Path(root_runs) / f"sweep_{sweep_name}" / label
    res_dir = Path(root_results) / f"sweep_{sweep_name}" / label
    
    seeds = a.seeds if a.seeds_given else spec.get("seeds", [0])
    variants = planned_runs(spec, sweep_name)
    
    print(f"\n##### sweep {sweep_name}: {len(variants)} settings x seeds {seeds} -> {out}", flush=True)
    info = dict(
        version=a.version, 
        sweep=sweep_name, 
        settings_label=label, 
        flags_on_every_run=every,
        sweep_fixed=spec["fixed"], 
        seeds=seeds, 
        test=a.test)
    
    write_settings(out, **info)
    failed, runs = run_variants(variants, seeds, out, a, to_main, shard)
    if wait:
        wait_for(runs)
    
    write_settings(res_dir, **info)
    note = f"Version {a.version}. Flags on every run: {' '.join(every) or '(none: main.py defaults)'}. Sweep fixed: {' '.join(spec['fixed']) or '(none)'}.\n"
    
    return summarize(out, spec, sweep_name, res_dir, note), spec, failed


def tune(a, extra, shard, root_runs, root_results):
    user = label_flags(extra[len(TEST_SETTINGS):] if a.test else extra)
    chosen, failed = [], []
    for name in ["hparams", "loss_weights"]:
        res, spec, f = run_sweep(
            f"sweeps/{name}.json", 
            a, user, extra, shard, 
            root_runs, root_results,
            wait=shard[1] > 1, 
            extra_fixed=chosen
        )
        
        failed += f
        
        if res is None:
            raise SystemExit(f"tuning stopped: no finished runs in sweep {name}")
        
        flags, setting = best_flags(res, spec, "none")
        chosen += flags
        print(f"tune: best {name} setting = {setting} -> {flags}", flush=True)
        
    tuned = Path(root_results) / "tuned.json"
    tuned.write_text(json.dumps(
        {"flags": chosen, 
        "version": a.version, 
        "chosen_by": "held-out Dice of --method none",
        "date": time.strftime("%Y-%m-%d %H:%M")
        }, indent=2)
    )
    
    print(f"\ntuned settings {chosen} -> {tuned}\nEvery later run_all command with --version {a.version} uses them.")
    return failed



def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--results", default="results")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--download_only", action="store_true")
    ap.add_argument("--version", default="v2")
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--sweep", default=None)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--no_tuned", action="store_true")
    ap.add_argument("--all_knobs", action="store_true")
    ap.add_argument("--keep_models", default="best", choices=["best", "per_method", "all"])
    a, extra = ap.parse_known_args() # anything not listed above is in main.py
    a.seeds_given = "--seeds" in sys.argv
    
    shard = tuple(int(x) for x in a.shard.split("/"))

    # test without gpu or just get temp data
    if a.test:
        a.data_root, a.out, a.results = "mock_data", "mock_runs", "mock_results"
        a.seeds = a.seeds if a.seeds_given else [0]
        extra = TEST_SETTINGS + extra
        
        subprocess.run([sys.executable, "-m", "scripts.mock_data", "--out", a.data_root], check=True)
        
        if not (Path(a.data_root) / "depth").is_dir(): # fake depth maps for --depth tests
            subprocess.run(
                [sys.executable, "-m", "scripts.precompute_depth", "--data_root", a.data_root,
                    "--depth_dir", f"{a.data_root}/depth", "--model", "fake"], check=True)
            
    else:
        get_data(a.data_root) # real data: download if missing
        if a.download_only:
            return


    root_runs, root_results = Path(a.out) / a.version, Path(a.results) / a.version
    user = label_flags(extra[len(TEST_SETTINGS):] if a.test else extra)
    
    if a.tune:
        failed = tune(a, extra, shard, root_runs, root_results)
        print(f"\nfailed runs: {failed if failed else 'none'}")
        return

    # tuned.json - made from --tune - used for every run after the initial tuning is done
    tuned_file = root_results / "tuned.json"
    tuned = [] if a.no_tuned or not tuned_file.exists() else json.loads(tuned_file.read_text())["flags"]
    if tuned:
        print(f"using tuned settings from {tuned_file}: {' '.join(tuned)}")
    
    elif not a.no_tuned:
        print(f"no {tuned_file} yet: main.py defaults (run --tune first)")
    
    every = tuned + user

    if a.sweep:
        _, _, failed = run_sweep(a.sweep, a, every, tuned + extra, shard, root_runs, root_results)
        print(f"\nfailed runs: {failed if failed else 'none'}")
        return

    # all 9 VARIANTS (mock runs with --all_knobs)
    variants = VARIANTS + (ALL_KNOBS if a.test and a.all_knobs else [])
    label = flags_label(every)
    out, res_dir = root_runs / label, root_results / label
    info = dict(version=a.version, settings_label=label, flags_on_every_run=every, tuned=tuned, seeds=a.seeds, test=a.test)
    
    write_settings(out, **info)
    failed, _ = run_variants(variants, a.seeds, out, a, tuned + extra, shard)

    # check every run folder
    print("\n=== checking outputs ===")
    ok = True
    for run in sorted(p for p in out.iterdir() if p.is_dir()):
        problems = check(run)
        ok &= not problems
        print(f"{'OK  ' if not problems else 'FAIL'} {run.name:20s} {'; '.join(problems)}")

    # tables + plots across all runs
    print("\n=== building results ===")
    write_settings(res_dir, **info)
    
    subprocess.run([sys.executable, "-m", "evaluation.results", "--runs", str(out), "--out", str(res_dir)])

    print(f"\nfailed runs: {failed if failed else 'none'}")
    print("ALL GOOD" if ok and not failed else "SOMETHING FAILED (see FAIL lines / failed runs above)")


if __name__ == "__main__":
    main()
