import os
import json, numpy as np, pandas as pd
from style import *
import os
R = os.environ.get("RESULTS_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "revision_results"))
OUT = os.environ.get("FIG_DIR", "figures_out"); os.makedirs(OUT, exist_ok=True)
X = pd.read_excel(f"{R}/Revision_Results.xlsx", sheet_name=None)
COL = PALETTES["C"]
MRK = {"TFT": "o", "LSTM": "s", "TCN": "^", "Informer": "D", "Autoformer": "v", "LSTNet": "P", "NBEATS": "X"}
GRID = dict(color="#e4e4e4", lw=0.6)
EB = dict(lw=1.1, ms=3.8, capsize=2, elinewidth=0.7, capthick=0.7)
main = X["Main_MeanStd"]
short = lambda m: lab(m).replace("Seasonal naive (24 h)", "S. naive 24 h")

def legend_top(fig, h, l, ncol, y=1.0):
    fig.legend(h, l, loc="lower center", ncol=ncol, frameon=False, bbox_to_anchor=(0.5, y),
               handlelength=1.8, columnspacing=1.1)

# ---- Fig 3: RMSE vs horizon
fig, axes = plt.subplots(1, 3, figsize=(15 * CM, 6.4 * CM), sharey=True)
for ax, E, t in zip(axes, [24, 48, 72], "abc"):
    d = main[main.encoder == E]
    for m in DL:
        r = d[d.model == m].sort_values("horizon")
        ax.errorbar(r.horizon, r.RMSE_mean, yerr=r.RMSE_std, color=COL[m], marker=MRK[m], label=lab(m), **EB)
    r = d[d.model == "SeasonalNaive24"].sort_values("horizon")
    ax.plot(r.horizon, r.RMSE_mean, color="#7a7a7a", ls="--", lw=1.1, label=lab("SeasonalNaive24"))
    ax.set_xticks([6, 12, 24]); ax.set_xlabel("Forecast horizon (h)"); ax.grid(axis="y", **GRID)
    panel_label(ax, f"({t}) Encoder = {E} h", y=-0.32)
axes[0].set_ylabel("RMSE (MVA)")
fig.tight_layout(w_pad=1.0)
h, l = axes[0].get_legend_handles_labels(); h = h[1:] + h[:1]; l = l[1:] + l[:1]; legend_top(fig, h, l, 4, y=0.98)
save(fig, f"{OUT}/Fig3_RMSE_vs_Horizon")

# ---- Fig 4: DM p-values
dm = X["DM_Test_Daily"]; dm = dm[dm.encoder == 48]
ms2 = DL + ["SeasonalNaive24"]
P = pd.DataFrame(np.nan, index=ms2, columns=ms2)
for _, r in dm.iterrows():
    if r.model_A in ms2 and r.model_B in ms2:
        P.loc[r.model_A, r.model_B] = P.loc[r.model_B, r.model_A] = r.p_value
from matplotlib.colors import LinearSegmentedColormap
cmap = LinearSegmentedColormap.from_list("pv", ["#2E4057", "#00798C", "#9FD3C7", "#F4F1E8"])
fig, ax = plt.subplots(figsize=(12 * CM, 10.5 * CM))
im = ax.imshow(P.values.astype(float), cmap=cmap, vmin=0, vmax=0.2)
for i in range(len(ms2)):
    for j in range(len(ms2)):
        if i != j:
            p = P.iloc[i, j]; s = "<0.001" if p < 0.001 else f"{p:.3f}"
            ax.text(j, i, s, ha="center", va="center", fontsize=7.5, color="white" if p < 0.07 else "black")
ax.set_xticks(range(len(ms2))); ax.set_yticks(range(len(ms2)))
ax.set_xticklabels([short(m) for m in ms2], rotation=45, ha="right"); ax.set_yticklabels([short(m) for m in ms2])
for s in ax.spines.values(): s.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.set_label("Diebold–Mariano p-value"); cb.outline.set_linewidth(0.5)
save(fig, f"{OUT}/Fig4_DM_pvalues")

# ---- Fig 5: per-step RMSE
ps = X["Per_Step"]; ps = ps[ps.encoder == 48]
fig, ax = plt.subplots(figsize=(13.5 * CM, 7.6 * CM))
for m in DL:
    r = ps[ps.model == m].sort_values("step")
    ax.plot(r.step, r.RMSE_mean, color=COL[m], marker=MRK[m], ms=3, lw=1.1, label=lab(m))
    ax.fill_between(r.step, r.RMSE_mean - r.RMSE_std, r.RMSE_mean + r.RMSE_std, color=COL[m], alpha=0.15, lw=0)
r = ps[ps.model == "SeasonalNaive24"].sort_values("step")
ax.plot(r.step, r.RMSE_mean, color="#7a7a7a", ls="--", lw=1.1, label=lab("SeasonalNaive24"))
ax.set_xlabel("Forecast step (h)"); ax.set_ylabel("RMSE (MVA)"); ax.set_xticks([1, 4, 8, 12, 16, 20, 24])
ax.grid(axis="y", **GRID); ax.legend(ncol=2, frameon=False, loc="lower right")
save(fig, f"{OUT}/Fig5_PerStep_RMSE")

# ---- Fig 6: encoder sensitivity
fig, axes = plt.subplots(1, 3, figsize=(15 * CM, 6.4 * CM))
for ax, H, t in zip(axes, [6, 12, 24], "abc"):
    d = main[main.horizon == H]
    for m in DL:
        r = d[d.model == m].sort_values("encoder")
        ax.errorbar(r.encoder, r.RMSE_mean, yerr=r.RMSE_std, color=COL[m], marker=MRK[m], label=lab(m), **EB)
    ax.set_xticks([24, 48, 72]); ax.set_xlabel("Encoder length (h)"); ax.grid(axis="y", **GRID)
    panel_label(ax, f"({t}) Horizon = {H} h", y=-0.32)
axes[0].set_ylabel("RMSE (MVA)")
fig.tight_layout(w_pad=1.0)
h, l = axes[0].get_legend_handles_labels(); legend_top(fig, h, l, 4, y=0.98)
save(fig, f"{OUT}/Fig6_Encoder_Sensitivity")

# ---- Fig 8: monthly RMSE
mo = X["By_Month_H24"]; mo = mo[mo.encoder == 48]
fig, ax = plt.subplots(figsize=(14 * CM, 7.6 * CM))
for m in DL + ["SeasonalNaive24"]:
    r = mo[mo.model == m].sort_values("month")
    ax.plot(r.month, r.RMSE, color=COL[m] if m in DL else "#7a7a7a", marker=MRK.get(m), ms=3.2, lw=1.1,
            ls="--" if m not in DL else "-", label=lab(m))
ax.set_xticks(range(1, 13)); ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
ax.set_xlabel("Month of 2018 (test year)"); ax.set_ylabel("RMSE (MVA)"); ax.grid(axis="y", **GRID)
fig.tight_layout()
h, l = ax.get_legend_handles_labels(); legend_top(fig, h, l, 4, y=0.98)
save(fig, f"{OUT}/Fig8_Monthly_RMSE")

# ---- Fig 9: peak-load analysis
pk = X["Peak_Points"]; pk = pk[pk.encoder == 48].set_index("model")
dp = X["Daily_Peak"]; dp = dp[dp.encoder == 48].set_index("model")
fig, axes = plt.subplots(1, 3, figsize=(15 * CM, 6.8 * CM), sharey=True)
items = [(pk["RMSE"], "RMSE (MVA)", "(a) RMSE at peak hours"),
         (pk["under_rate"], "Under-forecast hours (%)", "(b) Under-forecast peak hours"),
         (dp["peak_abs_err"], "MAE (MVA)", "(c) Daily peak magnitude error")]
yy = np.arange(len(ms2))[::-1]
for ax, (s_, xl, t) in zip(axes, items):
    v = [s_[m] for m in ms2]
    bars = ax.barh(yy, v, height=0.72, color=[COL[m] for m in ms2], edgecolor=["none"] * 7 + ["#5a5a5a"], lw=0.5)
    bars[-1].set_hatch("////")
    ax.set_yticks(yy); ax.set_yticklabels([short(m) for m in ms2])
    ax.set_xlabel(xl); ax.grid(axis="x", **GRID); ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    panel_label(ax, t, y=-0.30)
fig.tight_layout(w_pad=0.8)
save(fig, f"{OUT}/Fig9_Peak_Load")

# ---- prediction based (seed 42)
pr = {m: pd.read_csv(f"{R}/pred/pred_{m}_E48_s42.csv.gz", dtype={"trafo_id": str}) for m in DL}
base = pd.read_csv(f"{R}/pred/baselines_test.csv.gz", dtype={"trafo_id": str})
key = ["trafo_id", "t0", "step"]
Mx = pr["TFT"][key + ["target_idx", "actual"]].copy()
for m in DL:
    Mx[m] = pr[m]["pred"].values if (pr[m][key].values == Mx[key].values).all() else \
        Mx.merge(pr[m][key + ["pred"]], on=key, how="left")["pred"].values
Mx = Mx.merge(base[key + ["SeasonalNaive24"]], on=key, how="left")
flag = {}
for g, d in Mx.drop_duplicates(["trafo_id", "target_idx"]).sort_values(["trafo_id", "target_idx"]).groupby("trafo_id"):
    y = d.set_index("target_idx")["actual"]; rid = (y != y.shift()).cumsum()
    rl = y.groupby(rid).transform("size"); pos = y.groupby(rid).cumcount()
    flag[g] = (y.abs() <= 1e-6) | ((rl >= 3) & (pos >= 1))
Mx["flag"] = [flag[g].get(t, False) for g, t in zip(Mx.trafo_id, Mx.target_idx)]
C = Mx[~Mx.groupby(["trafo_id", "t0"])["flag"].transform("any")].copy()
day = C[((C.t0 - 35063) % 24) == 0]
rm = day.groupby(["trafo_id", "t0"]).apply(lambda d: np.mean([np.sqrt(np.mean((d[m] - d.actual) ** 2)) for m in DL]))
gsel, tsel = (rm - rm.median()).abs().idxmin()
Wd = day[(day.trafo_id == gsel) & (day.t0 == tsel)].sort_values("step")
print("rep window", gsel, pd.Timestamp("2018-01-01") + pd.Timedelta(hours=int(tsel - 35063)))
fig, axes = plt.subplots(2, 4, figsize=(15 * CM, 8.4 * CM), sharex=True, sharey=True)
for ax, m in zip(axes.ravel(), ms2):
    ax.plot(Wd.step - 1, Wd.actual, color="black", lw=1.2, label="Actual")
    ax.plot(Wd.step - 1, Wd[m], color=COL[m] if m in DL else "#7a7a7a", lw=1.1, ls="--" if m not in DL else "-",
            marker=MRK.get(m), ms=2.4, label="Forecast")
    mae = np.mean(np.abs(Wd[m] - Wd.actual))
    ax.set_title(f"{short(m)}\nMAE = {mae:.2f} MVA", fontsize=FS["tick"], pad=3)
    ax.grid(**GRID); ax.set_xticks([0, 6, 12, 18, 23])
for ax in axes[1]: ax.set_xlabel("Hour of day")
for ax in axes[:, 0]: ax.set_ylabel("Load (MVA)")
fig.tight_layout(h_pad=0.6, w_pad=0.4)
from matplotlib.lines import Line2D
h = [Line2D([], [], color="black", lw=1.2), Line2D([], [], color="#666666", lw=1.1, marker="o", ms=2.4)]
legend_top(fig, h, ["Actual", "Forecast (model color)"], 2, y=0.98)
save(fig, f"{OUT}/Fig11_Representative_Day")

fig, axes = plt.subplots(2, 4, figsize=(15 * CM, 8.4 * CM), sharex=True, sharey=True)
bins = np.linspace(-6, 6, 97)
for ax, m in zip(axes.ravel(), ms2):
    e = (C[m] - C.actual).values
    ax.hist(e, bins=bins, color=COL[m] if m in DL else "#9a9a9a", alpha=0.9, density=True)
    ax.axvline(0, color="black", lw=0.7)
    ax.set_title(f"{short(m)}\nmean = {e.mean():.2f}, sd = {e.std():.2f}", fontsize=FS["tick"], pad=3)
for ax in axes[1]: ax.set_xlabel("Residual (MVA)")
for ax in axes[:, 0]: ax.set_ylabel("Density")
fig.tight_layout(h_pad=0.6, w_pad=0.4)
save(fig, f"{OUT}/Fig12_Residuals")
