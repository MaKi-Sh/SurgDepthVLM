import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = "/mnt/hdd/SCARED_Stereo_Outputs/metrics"
METHODS = [  # name, csv, color
    ("FoundationStereo", "deeplearning.csv", "#257de0"),
    ("SGBM", "classical.csv", "#f47230"),
    ("Mono (Metric3D)", "mono.csv", "#00b894"),
]
PANELS = [  # column, title, multiplier to get %
    ("abs_rel", "Abs. relative error\n(lower is better)", 100),
    ("delta_110", "Pixels within 10%\n(higher is better)", 1),
    ("skipped_pct", "Pixels with no prediction\n(lower is better)", 1),
]
EXCLUDE = ["dataset_4", "dataset_5"]  # bad calibration

means = {}
for name, csv, _ in METHODS:
    df = pd.read_csv(f"{ROOT}/{csv}").replace([np.inf, -np.inf], np.nan)
    df = df[~df["dataset"].isin(EXCLUDE)]
    means[name] = df[[c for c, _, _ in PANELS]].mean()

names = [m[0] for m in METHODS]
colors = [m[2] for m in METHODS]
plt.rcParams.update({"font.size": 11, "text.color": "#222", "axes.labelcolor": "#555"})
fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
for ax, (col, title, scale) in zip(axes, PANELS):
    values = [means[n][col] * scale for n in names]
    ax.barh(names, values, color=colors, height=0.5)
    for y, v in enumerate(values):
        ax.annotate(f"{v:.1f}%", (v, y), xytext=(5, 0), textcoords="offset points", va="center")
    ax.set_title(title, fontsize=11, loc="left")
    ax.set_xlim(0, max(values) * 1.2)
    ax.xaxis.set_major_locator(plt.MaxNLocator(5, integer=True))
    ax.xaxis.set_major_formatter("{x:.0f}%")
    ax.grid(axis="x", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.spines["left"].set_color("#bbb")
axes[0].invert_yaxis()  # first method on top
fig.suptitle("Disparity accuracy on SCARED (datasets 4 and 5 excluded)", x=0.01, ha="left", fontweight="bold")
fig.tight_layout()
fig.savefig("depth_comparison.png", dpi=200)
print(pd.DataFrame(means).T.round(3))
