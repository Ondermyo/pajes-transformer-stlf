import os
import sys, numpy as np, pandas as pd
from style import *
import os
R = os.environ.get("RESULTS_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "revision_results"))
bt = pd.read_excel(f"{R}/Revision_Results.xlsx", sheet_name="By_Transformer")
bt = bt[(bt.encoder == 48) & (bt.horizon == 24)].copy(); bt["trafo_id"] = bt.trafo_id.astype(str)
agg = bt.groupby(["model", "trafo_id"])[["RMSE", "R2", "MAPE"]].agg(["mean", "std"])
TR = ["13", "20", "5", "7"]; models = DL + ["SeasonalNaive24"]
def make(pal, out):
    COL = PALETTES[pal]
    fig, axes = plt.subplots(3, 1, figsize=(15 * CM, 15.5 * CM))
    w = 0.105; x = np.arange(len(TR))
    spec = [("RMSE", "RMSE (MVA)", "(a) RMSE", None), ("R2", r"$R^2$", r"(b) $R^2$", (0, 1)),
            ("MAPE", "MAPE (%)", "(c) MAPE", None)]
    for ax, (met, yl, pl, lim) in zip(axes, spec):
        for i, m in enumerate(models):
            mu = [agg.loc[(m, t), (met, "mean")] for t in TR]
            sd = [agg.loc[(m, t), (met, "std")] if m in DL else 0 for t in TR]
            base = m not in DL
            ax.bar(x + (i - (len(models) - 1) / 2) * w, mu, w, yerr=sd if not base else None,
                   color=COL[m], edgecolor="#5a5a5a" if base else "none", lw=0.5,
                   hatch="////" if base else None, label=lab(m),
                   error_kw=dict(lw=0.6, capsize=1.5, capthick=0.6, ecolor="#222222"))
        ax.set_ylabel(yl); ax.set_xticks(x); ax.set_xticklabels([f"Transformer {t}" for t in TR])
        ax.grid(axis="y", color="#e4e4e4", lw=0.6); ax.set_axisbelow(True)
        if lim: ax.set_ylim(*lim)
        panel_label(ax, pl, y=-0.20)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.065),
               handlelength=1.4, columnspacing=1.2)
    fig.tight_layout(h_pad=2.2)
    save(fig, out)
OUT = os.environ.get("FIG_DIR", "figures_out"); os.makedirs(OUT, exist_ok=True)
make("C", os.path.join(OUT, "Fig7_Transformer_Level"))
