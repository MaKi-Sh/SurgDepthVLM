import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = "/mnt/hdd/SCARED_Stereo_Outputs/metrics"
METHODS = [  # name, csv, color
    ("FoundationStereo", "deeplearning.csv", "#257de0"),
    ("SGBM", "classical.csv", "#f47230"),
    ("Mono (Metric3D)", "mono.csv", "#00b894"),
]
EXCLUDE = ["dataset_4", "dataset_5"]  # bad calibration
WINDOW = 101  # frames in the rolling median; 1 = raw values
Y_MAX = 30  # %, errors above this are cut off

cols = {}
for name, csv, _ in METHODS:
    df = pd.read_csv(f"{ROOT}/{csv}").replace([np.inf, -np.inf], np.nan)
    df = df[~df["dataset"].isin(EXCLUDE)]
    cols[name] = df.set_index("path")["abs_rel"] * 100
data = pd.DataFrame(cols).dropna()  # frames that all three methods have

# Put frames in their real order (frame 2 before frame 10)
def natural(path):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", path)]

data = data.loc[sorted(data.index, key=natural)]
dataset = data.index.str.split("/").str[0]
sequence = data.index.str.rsplit("/", n=1).str[0]  # never smooth across videos
smooth = data.groupby(sequence, sort=False).transform(
    lambda s: s.rolling(WINDOW, center=True, min_periods=1).median()
)

plt.rcParams.update({"font.size": 11, "text.color": "#222", "axes.labelcolor": "#555"})
fig, ax = plt.subplots(figsize=(14, 5))
x = np.arange(len(data))
for name, _, color in METHODS:
    ax.plot(x, smooth[name], color=color, linewidth=1.3, label=name)

# Mark where each dataset starts and ends
for i, d in enumerate(dict.fromkeys(dataset)):
    idx = np.flatnonzero(dataset == d)
    if i % 2:
        ax.axvspan(idx[0], idx[-1] + 1, color="#f3f3f3", zorder=0)
    ax.text(idx.mean(), Y_MAX * 0.97, d.split("_")[-1], ha="center", va="top", color="#555")

ax.set_xlim(0, len(data))
ax.set_ylim(0, Y_MAX)
ax.yaxis.set_major_formatter("{x:.0f}%")
ax.xaxis.set_major_formatter("{x:,.0f}")
ax.set_xlabel("Frame, in order (shading and numbers mark the SCARED dataset)")
ax.set_ylabel("Abs. relative disparity error")
ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
ax.set_axisbelow(True)
ax.tick_params(length=0)
ax.spines[["top", "right"]].set_visible(False)
ax.spines[["left", "bottom"]].set_color("#bbb")
leg = ax.legend(frameon=False, ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.13))
for line in leg.get_lines():
    line.set_linewidth(3)
ax.set_title(f"Disparity error on every SCARED frame, lower is better ({WINDOW}-frame rolling median)",
             loc="left", fontweight="bold")
fig.tight_layout()
fig.savefig("depth_lines.png", dpi=200)
print(len(data), "frames,", len(set(sequence)), "sequences")
print("Smoothed points above the axis limit (%):")
print((smooth > Y_MAX).mean().mul(100).round(2))
