#generated and verified outputs with the raw data
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).parent
BASE, MINE, color = "#9A948A", "#B35C00", "#26A69A"   # baseline/without, with (my method), color-only
INK, MUTED, GRID = "#14171A", "#6B7280", "#E5E1D8"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False})


def ptag(p):
    return f"p {p:.3f}".replace("0.", ".") + ("  significant" if p < 0.05 else "  not significant")


def finish(fig, ax, name, title, note=None):
    ax.set_title(title, loc="left", fontsize=14, fontweight="bold", color=INK, pad=14)
    if note:
        fig.text(0.01, 0.01, note, fontsize=9, color=MUTED, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.05 if note else 0, 1, 1))
    fig.savefig(OUT / f"{name}.png", dpi=200, facecolor="white")
    plt.close(fig)
    print("saved", name)


def paired(name, title, rows, labels, lo, hi, xlabel, baseline=None, note=None):
    """rows: (label, without, with, diff_text, p). Two thin bars per row + diff + significance."""
    fig, ax = plt.subplots(figsize=(10, 1.0 + 0.95 * len(rows)))
    h = 0.34
    for i, (lab, a, b, d, p) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.barh(y + h / 2 + 0.02, a - lo, h, left=lo, color=BASE)
        ax.barh(y - h / 2 - 0.02, b - lo, h, left=lo, color=MINE)
        ax.text(a + (hi - lo) * 0.01, y + h / 2 + 0.02, f"{a:.3f}", va="center", fontsize=9, color=MUTED)
        ax.text(b + (hi - lo) * 0.01, y - h / 2 - 0.02, f"{b:.3f}", va="center", fontsize=9, color=INK, fontweight="bold")
        ax.text(hi + (hi - lo) * 0.10, y, d, va="center", ha="right", fontsize=13, fontweight="bold",
                color=color if d.startswith("+") else MINE)
        ax.text(hi + (hi - lo) * 0.13, y, ptag(p), va="center", fontsize=10,
                color=color if p < 0.05 else MUTED, fontweight="bold" if p < 0.05 else "normal")
    if baseline is not None:
        ax.axvline(baseline, color=INK, ls="--", lw=1.2)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=11)
    ax.set_xlim(lo, hi)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    hs = [plt.Rectangle((0, 0), 1, 1, color=BASE), plt.Rectangle((0, 0), 1, 1, color=MINE)]
    if baseline is not None:
        hs.append(plt.Line2D([0], [0], color=INK, ls="--", lw=1.2)); labels = labels + [f"Baseline {baseline:.3f}"]
    ax.legend(handles=hs, labels=labels, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, fontsize=10)
    fig.subplots_adjust(right=0.62)
    ax.set_title(title, loc="left", fontsize=14, fontweight="bold", color=INK, pad=30)
    if note:
        fig.text(0.01, 0.01, note, fontsize=9, color=MUTED, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.06 if note else 0, 0.80, 1))
    fig.savefig(OUT / f"{name}.png", dpi=200, facecolor="white")
    plt.close(fig)
    print("saved", name)


UNSEEN = "Average Dice on the 3 unseen hospitals (ColonDB, CVC-300, ETIS)"

# 1. Seen vs new hospitals
methods = ["Baseline (= PraNet)", "Random pasting", "Version 2 aim (ours_v2c)", "ours_best", "reweight_best", "color + fine-tune"]
seen = [0.899, 0.893, 0.899, 0.892, 0.878, 0.889]
new = [0.736, 0.727, 0.726, 0.758, 0.759, 0.770]
cols = [BASE, BASE, MINE, MINE, MINE, color]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
for ax, vals, lo, hi, t in [(axes[0], seen, 0.85, 0.91, "Training hospitals (Kvasir, ClinicDB)"),
                            (axes[1], new, 0.70, 0.78, "New hospitals (ColonDB, CVC-300, ETIS)")]:
    y = np.arange(len(methods))[::-1]
    ax.barh(y, np.array(vals) - lo, 0.55, left=lo, color=cols)
    ax.axvline(vals[0], color=INK, ls="--", lw=1.2)
    for yi, v in zip(y, vals):
        d = 100 * (v - vals[0])
        ax.text(v + (hi - lo) * 0.01, yi, f"{v:.3f}" + ("" if yi == y[0] else f"  ({d:+.1f})"), va="center", fontsize=9.5)
    ax.set_xlim(lo, hi); ax.set_title(t, loc="left", fontsize=12, fontweight="bold")
    ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Average Dice")
axes[0].set_yticks(np.arange(len(methods))[::-1]); axes[0].set_yticklabels(methods)
fig.suptitle("Same hospital: no gain. New hospitals: the gains.", x=0.01, ha="left", fontsize=14, fontweight="bold")
fig.text(0.01, 0.01, "3 seeds. Dashed = baseline; (±) = points vs baseline. Bars do not start at 0.", fontsize=9, color=MUTED)
fig.tight_layout(rect=(0, 0.05, 1, 0.95)); fig.savefig(OUT / "fig_seen_vs_new.png", dpi=200, facecolor="white"); plt.close(fig)
print("saved fig_seen_vs_new")

# 2. Aim: share of pastes in the smallest / faintest fifth (fixed ruler)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
names = ["v1 (ours)", "v2 (ours_v2c)", "ours_best", "reweight_best"]
data = {"Smallest fifth": ([24.8, 41.9, 54.4, 45.0], [7.3, 9.4, 17.9, 16.7], [None, 0.056, 0.080, 0.122]),
        "Faintest fifth": ([17.1, 38.0, 48.5, 41.1], [1.8, 7.8, 10.3, 6.7], [None, 0.057, 0.041, 0.032])}
for ax, (t, (m, sd, p)) in zip(axes, data.items()):
    y = np.arange(len(names))[::-1]
    ax.barh(y, m, 0.55, xerr=sd, color=[BASE, MINE, MINE, MINE], error_kw=dict(ecolor=MUTED, lw=1, capsize=3))
    ax.axvline(20, color=INK, ls="--", lw=1.2); ax.text(20.5, y[0] + 0.45, "random = 20%", fontsize=9)
    for yi, v, pp in zip(y, m, p):
        ax.text(2, yi, f"{v:.0f}%", va="center", color="white", fontsize=10, fontweight="bold")
        if pp is not None:
            ax.text(75, yi, ptag(pp).replace("  ", "\n"), va="center", fontsize=8.5,
                    color=color if pp < 0.05 else MUTED)
    ax.set_xlim(0, 90); ax.set_title(t, loc="left", fontsize=12, fontweight="bold")
    ax.set_xlabel("Share of pastes (%), mean ± sd over 3 seeds")
    ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(axis="y", length=0)
axes[0].set_yticks(np.arange(len(names))[::-1]); axes[0].set_yticklabels(names)
fig.suptitle("Version 2 aimed at small and faint polyps; version 1 didn't", x=0.01, ha="left", fontsize=14, fontweight="bold")
fig.text(0.01, 0.01, "p = one-sample t-test vs random (20%), 3 seeds.", fontsize=9, color=MUTED)
fig.tight_layout(rect=(0, 0.05, 1, 0.94)); fig.savefig(OUT / "fig_aim_shares.png", dpi=200, facecolor="white"); plt.close(fig)
print("saved fig_aim_shares")

# 3. Worst polyps (A6)
paired("fig_worst_polyps", "The smallest and faintest polyps improved ~5 points (not significant)",
       [("Smallest fifth (168)", 0.422, 0.469, "+4.7", 0.053),
        ("Faintest fifth (168)", 0.546, 0.594, "+4.7", 0.117),
        ("Small or faint (252)", 0.525, 0.552, "+2.7", 0.108),
        ("Medium and large (501)", 0.813, 0.816, "+0.3", 0.001),
        ("All polyps (836)", 0.730, 0.736, "+0.5", 0.037)],
       ["Baseline", "Version 2 aim"], 0.0, 1.0, "Mean per-polyp Dice",
       note="All 836 test polyps; one seed each; paired Wilcoxon over polyps (does not include seed-to-seed variation). No random-paste control.")

# 4. Fine-tune (A7)
paired("fig_finetune", "Fine-tuning on all the data adds little",
       [("Baseline + color", 0.764, 0.770, "+0.6", 0.326),
        ("My loop (ours_best)", 0.758, 0.749, "−0.9", 0.334)],
       ["No fine-tune", "Fine-tuned (+3 epochs on all 1,450 images)"], 0.70, 0.78, UNSEEN, baseline=0.736,
       note="3 seeds, Welch t-test. Headline +3.4 = color +2.8 (p .015) + fine-tune +0.6 (p .326). Fine-tune without color was not run.")

# 5. color ablation (A8)
paired("fig_color_ablation", "color changes alone give most of the gain",
       [("Baseline", 0.736, 0.764, "+2.8", 0.015),
        ("My loop (ours_best)", 0.738, 0.758, "+2.0", 0.047)],
       ["Without color changes", "With color changes (photo_aug 1.5)"], 0.70, 0.78, UNSEEN, baseline=0.736,
       note="3 seeds, Welch t-test.")

hosp = [("Kvasir (seen)", 0.900, 0.896, "−0.4", 0.435), ("ClinicDB (seen)", 0.898, 0.876, "−2.2", 0.090),
        ("ColonDB (new)", 0.707, 0.723, "+1.6", 0.014), ("CVC-300 (new)", 0.869, 0.882, "+1.3", 0.463),
        ("ETIS (new)", 0.633, 0.688, "+5.5", 0.026)]
paired("fig_color_per_hospital", "color changes help most on ETIS, the most different hospital", hosp,
       ["Baseline", "Baseline + color changes"], 0.55, 0.95, "Dice per test hospital", note="3 seeds, Welch t-test.")

# 6. Poisson ablation (A9)
paired("fig_poisson_ablation", "Poisson pasting alone didn't help pasting",
       [("Random pasting", 0.727, 0.726, "−0.1", 0.890),
        ("My loop (ours_best)", 0.750, 0.758, "+0.8", 0.322)],
       ["Soft-edge paste", "Poisson paste"], 0.70, 0.78, UNSEEN, baseline=0.736,
       note="3 seeds, Welch t-test. Random + Poisson vs baseline: −1.1 (p .327).")
