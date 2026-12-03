# Miss-Driven Targeted Copy-Paste for Polyp Segmentation

CSDS 465 final project. I used a U-Net (ResNet-34) for polyp segmentation and adjusted the training loop to find misses in a set of held-out polyps and paste more polyps like them. I tested against colour augmentation and other baselines on the PraNet split, 3 seeds each, and ran ablation studies with different parameters and pipeline options to find the best model structure and image processing, and to better understand the generalization problem between hospitals.

## Main finding
Significance testing is where the most interesting information came from. Most copy-paste methods and targeting pipelines were statistically insignificant, or in many cases significantly negative, for cross-hospital generalization. All methods scored well on the same-hospital test sets, but the number of difficult polyps is small compared to the whole set. Even with copy-paste additions, none of the copy-paste variants I tested reached a significant improvement. Reweighting showed potential, and future work can test against inpainting methods. For generalization, significant gains came from high-range colour variation, while targeting was often a hindrance. Further research should focus on cross-hospital image quality normalization and consistency, or on methods that hide these features while keeping meaningful polyp information. There is also seemingly a correlation between improvements in generalization with a reduction in same hospital accuracy.

![Seen vs new hospitals](charts/fig_seen_vs_new.png)

## Setup
The dataset is not included. It is the PraNet train/test release, downloaded by the first command below. The original PraNet paper is: https://github.com/DengPingFan/PraNet

    cd code
    pip install -r requirements.txt
    python run_all.py --download_only

## Running
From inside `code/`:

    python run_all.py --tune                          # tune lr / weight decay / loss weights
    python run_all.py --sweep sweeps/<name>.json      # one tuning sweep
    python run_all.py                                 # all methods, 3 seeds
    python -m evaluation.significance --runs ../runs/v2/<label> --out ../results/v2/<label>
    python -m evaluation.analysis --runs ../runs/v2/<label> --model_run ../runs/v2/<label>/none_s0
    python run_all.py --test --all_knobs --no_pretrained   # quick check on fake data

## Layout

    code/
      baseline/      data, augmentation, U-Net
      attachments/   the loop: discovery, targeting, pasting, DASA, style options
      preprocess/    colour normalization, frame crop, colour augmentation
      evaluation/    test scores, significance, sweeps, diagnostics
      scripts/       aim check, paste previews, depth maps
      sweeps/        settings for each tuning sweep
    results_final/   run configs and metrics, result tables, analysis
    charts/          result charts and the script that makes them

## Main flags
- `--method none|random|small|hard|ours|reweight`
- `--cluster dbscan|kmeans`
- `--embed model|both`
- `--focus small`
- `--photo_aug 1.5`
- `--paste_blend poisson`
- `--val_source clinicdb`
