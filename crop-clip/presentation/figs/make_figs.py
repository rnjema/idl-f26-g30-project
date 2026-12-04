"""Slide figures from 04 OOD-test numbers (04_eval-findings.md)."""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

out = sys.argv[1]
TEAL, GREY, RED, DARK = "#23707A", "#B3BAC0", "#C0504D", "#22323A"
plt.rcParams.update({"font.size": 15, "axes.spines.top": False, "axes.spines.right": False})
bb = ["CLIP\nViT-B/16", "CLIP\nViT-L/14", "DFN\nViT-H/14"]
x = np.arange(3); w = 0.38

# 1. main result: whole (A+LA) vs crop (E), OOD test, no bursts
whole = [36.11, 48.65, 46.62]; crop = [52.61, 57.91, 59.27]
fig, ax = plt.subplots(figsize=(8.6, 6.0))
ax.bar(x - w/2, whole, w, color=GREY, label="Whole photo (baseline)")
ax.bar(x + w/2, crop, w, color=TEAL, label="Crops (ours)")
for i in range(3):
    ax.text(x[i] - w/2, whole[i] + 0.8, f"{whole[i] + 1e-9:.1f}", ha="center", fontsize=12, color="#555")
    ax.text(x[i] + w/2, crop[i] + 0.8, f"{crop[i]:.1f}", ha="center", fontsize=12, color=TEAL, weight="bold")
    ax.text(x[i] + w/2, crop[i] + 4.2, f"+{crop[i]-whole[i]:.1f}", ha="center", fontsize=15, color=TEAL, weight="bold")
ax.axhline(52.0, ls="--", color=RED, lw=2, label="Leaderboard #1: AutoFT ViT-L/14 (52.0)")
ax.set_xticks(x, bb); ax.set_ylim(0, 70); ax.set_ylabel("OOD-test macro F1 (scored once)")
ax.yaxis.grid(alpha=0.3); ax.set_axisbelow(True)
ax.legend(loc="upper center", frameon=False, bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=13)
ax.set_title("Same fine-tune, only the input changes", weight="bold")
fig.tight_layout(); fig.savefig(f"{out}/fig_main_result.png", dpi=200)

# 2. where it helps: gain from cropping, day vs infrared, OOD test
day = [53.66 - 40.56, 62.93 - 57.14, 64.77 - 54.13]
ir = [51.02 - 32.89, 53.16 - 41.80, 53.44 - 40.51]
fig, ax = plt.subplots(figsize=(8.6, 5.4))
ax.bar(x - w/2, day, w, color="#D9A441", label="Day")
ax.bar(x + w/2, ir, w, color=DARK, label="Infrared (night)")
for i in range(3):
    ax.text(x[i] - w/2, day[i] + 0.3, f"+{day[i]:.1f}", ha="center", fontsize=13)
    ax.text(x[i] + w/2, ir[i] + 0.3, f"+{ir[i]:.1f}", ha="center", fontsize=13, weight="bold")
ax.set_xticks(x, bb); ax.set_ylim(0, 21); ax.set_ylabel("Crop − whole, OOD-test macro F1")
ax.yaxis.grid(alpha=0.3); ax.set_axisbelow(True); ax.legend(frameon=False, loc="upper right")
ax.set_title("Cropping helps night images most", weight="bold")
fig.tight_layout(); fig.savefig(f"{out}/fig_gain_day_ir.png", dpi=200)

# 3. ViT-H training curves, OOD val per epoch (03_c12_vith_*_metrics.txt)
ep = np.arange(11)
whole_c = [20.25, 46.99, 45.51, 49.01, 48.30, 47.42, 48.39, 48.71, 48.00, 47.98, 48.66]
crop_c = [22.19, 53.46, 57.53, 61.54, 60.18, 60.52, 62.05, 62.20, 62.75, 62.53, 62.30]
fig, ax = plt.subplots(figsize=(8.6, 5.4))
ax.plot(ep, crop_c, "o-", color=TEAL, lw=2.5, label="Crops")
ax.plot(ep, whole_c, "o-", color=GREY, lw=2.5, label="Whole photo")
ax.annotate("best 62.8", (8, 62.75), (6.6, 66), color=TEAL, weight="bold", fontsize=13)
ax.annotate("best 49.0", (3, 49.01), (2.4, 52.5), color="#555", fontsize=13)
ax.set_xlabel("Epoch (0 = zero-shot)"); ax.set_ylabel("OOD-val macro F1"); ax.set_ylim(0, 72)
ax.yaxis.grid(alpha=0.3); ax.set_axisbelow(True); ax.legend(frameon=False, loc="lower right")
ax.set_title("DFN ViT-H/14: crops pull ahead from epoch 1", weight="bold")
fig.tight_layout(); fig.savefig(f"{out}/fig_training_curve_vith.png", dpi=200)
