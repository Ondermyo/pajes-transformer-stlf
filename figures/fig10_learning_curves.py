import os, numpy as np, pandas as pd
from style import *
C = PALETTES["C"]
cv = pd.read_csv(os.environ.get("CURVES_CSV", "../results/round2/learning_curves.csv"))
cv["ep"] = cv["epoch"] + 1
MK = {"TFT": "o", "LSTM": "s", "TCN": "^", "Informer": "D", "Autoformer": "v", "LSTNet": "P", "NBEATS": "X"}
fig, ax = plt.subplots(figsize=(15 * CM, 7.2 * CM))
for m in DL:
    d = cv[cv.model == m].pivot(index="ep", columns="seed", values="val")
    mean, n = d.mean(axis=1), d.notna().sum(axis=1)
    full = mean[n == 3]
    mk = MK[m]
    ax.plot(full.index, full.values, color=C[m], lw=1.4, marker=mk, ms=3.2, label=lab(m))
    b = full.idxmin()
    ax.plot(b, full[b], mk, ms=8, mfc="none", mec=C[m], mew=1.3, zorder=5)
ax.set_xlabel("Epoch"); ax.set_ylabel("Validation MAE (MVA)")
ax.set_xlim(0.5, 17.5); ax.set_xticks([1, 4, 8, 12, 16]); ax.set_ylim(0.77, 1.09)
ax.grid(axis="y", lw=0.4, alpha=0.4)
ax.legend(ncol=1, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5), handlelength=1.8)
save(fig, os.path.join(os.environ.get("FIG_DIR", "."), "Fig10_Learning_Curves"))
