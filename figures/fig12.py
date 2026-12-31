import os
import numpy as np, pandas as pd, matplotlib.dates as mdates
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from style import *
OUT = os.environ.get("FIG_DIR", "figures_out"); os.makedirs(OUT, exist_ok=True)
import os
R = os.environ.get("RESULTS_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "revision_results"))
d = pd.read_pickle(f"{R}/data_prepared.pkl"); d["trafo_id"] = d.trafo_id.astype(str); d["Time"] = pd.to_datetime(d.Time)

# ---------------- Fig 1: load profiles
TRC = {"13": "#2E4057", "20": "#00798C", "5": "#66A182", "7": "#9C7FB0"}
FLAG = [("flag_zero", "#D1495B", "Out of service (zero load)"), ("flag_frozen", "#8a8a8a", "Frozen SCADA reading"),
        ("flag_gap", "#000000", "Missing timestamp")]
VAL, TEST = pd.Timestamp("2017-07-01"), pd.Timestamp("2018-01-01")
fig, axes = plt.subplots(4, 1, figsize=(15 * CM, 16 * CM))
for ax, tid, k in zip(axes, ["13", "20", "5", "7"], "abcd"):
    s = d[d.trafo_id == tid].set_index("Time").sort_index()
    y = s["load"].where(s["flag_any"] == 0); dy = y.resample("D")
    dmin, dmax, dmean = dy.min(), dy.max(), dy.mean()
    ax.axvspan(VAL, TEST, color="#F6E7C1", alpha=0.8, lw=0)
    ax.axvspan(TEST, s.index.max(), color="#DCEFEA", alpha=0.9, lw=0)
    ax.fill_between(dmin.index, dmin, dmax, color=TRC[tid], alpha=0.25, lw=0)
    ax.plot(dmean.index, dmean, color=TRC[tid], lw=0.8)
    ymax = np.nanmax(dmax.values); ypos = -0.07 * ymax
    for col, c, _ in FLAG:
        idx = s.index[s[col] == 1]
        if len(idx):
            ax.plot(idx, np.full(len(idx), ypos), "|", color=c, ms=6, mew=0.9)
    ax.set_ylim(2 * ypos, ymax * 1.08); ax.set_ylabel("Load (MVA)")
    ax.xaxis.set_major_locator(mdates.YearLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_xlim(pd.Timestamp("2013-12-15"), pd.Timestamp("2019-01-15"))
    ax.grid(axis="y", color="#e4e4e4", lw=0.6)
    panel_label(ax, f"({k}) Transformer {tid}", y=-0.26)
h = [Line2D([], [], color="#555555", lw=1.2), Patch(color="#555555", alpha=0.25, lw=0),
     Patch(color="#F6E7C1"), Patch(color="#DCEFEA")] + \
    [Line2D([], [], color=c, marker="|", ls="none", ms=8, mew=1.2) for _, c, _ in FLAG]
l = ["Daily mean", "Daily min–max", "Validation (07–12/2017)", "Test (2018)"] + [x for _, _, x in FLAG]
fig.tight_layout(h_pad=1.6)
fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.985), handlelength=1.6, columnspacing=1.0)
save(fig, os.path.join(OUT, "Fig1_Load_Profiles"))

# ---------------- Fig 2: correlation heat map (same encoding as the original analysis)
t = d.Time
X = pd.DataFrame({"Consumption": d.load.values,
                  "Hour_sin": np.sin(2 * np.pi * t.dt.hour / 24), "Hour_cos": np.cos(2 * np.pi * t.dt.hour / 24),
                  "Weekday_sin": np.sin(2 * np.pi * t.dt.dayofweek / 7), "Weekday_cos": np.cos(2 * np.pi * t.dt.dayofweek / 7),
                  "Month_sin": np.sin(2 * np.pi * t.dt.month / 12), "Month_cos": np.cos(2 * np.pi * t.dt.month / 12),
                  "time_idx": d.time_idx.values})
Cm = X.corr().values
cmap = LinearSegmentedColormap.from_list("div", ["#2E4057", "#00798C", "#F4F1E8", "#EDAE49", "#D1495B"])
fig, ax = plt.subplots(figsize=(12 * CM, 10.5 * CM))
im = ax.imshow(Cm, cmap=cmap, vmin=-1, vmax=1)
n = Cm.shape[0]
for i in range(n):
    for j in range(n):
        v = Cm[i, j]; v = 0.0 if abs(v) < 0.005 else v
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5, color="white" if abs(v) > 0.6 else "black")
ax.set_xticks(range(n)); ax.set_yticks(range(n))
ax.set_xticklabels(X.columns, rotation=45, ha="right"); ax.set_yticklabels(X.columns)
for sp in ax.spines.values(): sp.set_visible(False)
ax.tick_params(length=0)
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.set_label("Pearson correlation coefficient"); cb.outline.set_linewidth(0.5)
save(fig, os.path.join(OUT, "Fig2_Correlation"))
print(np.round(Cm[0], 2))
