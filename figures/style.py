import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import os
for f in ["Regular", "Bold", "Italic", "BoldItalic"]:
    p = f"/usr/share/fonts/truetype/liberation/LiberationSerif-{f}.ttf"
    if os.path.exists(p):
        fm.fontManager.addfont(p)
_names = {f.name for f in fm.fontManager.ttflist}
SERIF = next((n for n in ("Times New Roman", "Liberation Serif", "DejaVu Serif") if n in _names), "serif")
CM = 1 / 2.54
FS = dict(tick=8.5, label=9.5, legend=8.5, panel=9.5)
plt.rcParams.update({
    "font.family": SERIF, "font.size": FS["tick"],
    "axes.labelsize": FS["label"], "xtick.labelsize": FS["tick"], "ytick.labelsize": FS["tick"],
    "legend.fontsize": FS["legend"], "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "xtick.major.size": 3.5, "ytick.major.size": 3.5,
    "mathtext.fontset": "custom", "mathtext.rm": SERIF, "mathtext.it": SERIF + ":italic"})
DL = ["TFT", "LSTM", "TCN", "Informer", "Autoformer", "LSTNet", "NBEATS"]
LBL = {"NBEATS": "N-BEATS", "SeasonalNaive24": "Seasonal naive (24 h)",
       "SeasonalNaive168": "Seasonal naive (168 h)", "Persistence": "Persistence"}
lab = lambda m: LBL.get(m, m)
# palette C is used in the manuscript
PALETTES = {
 "A": {"TFT": "#1B3A5C", "LSTM": "#C8553D", "TCN": "#2A9D8F", "Informer": "#8D6A9F",
       "Autoformer": "#E0A33B", "LSTNet": "#6B8F4E", "NBEATS": "#4A4A4A", "SeasonalNaive24": "#BDBDBD"},
 "B": {"TFT": "#264653", "LSTM": "#E76F51", "TCN": "#8AB17D", "Informer": "#B5838D",
       "Autoformer": "#F4A261", "LSTNet": "#6D597A", "NBEATS": "#2B2B2B", "SeasonalNaive24": "#C9C9C9"},
 "C": {"TFT": "#2E4057", "LSTM": "#D1495B", "TCN": "#00798C", "Informer": "#9C7FB0",
       "Autoformer": "#EDAE49", "LSTNet": "#66A182", "NBEATS": "#30343F", "SeasonalNaive24": "#C4C4C4"},
}
def panel_label(ax, text, y=-0.30):
    ax.text(0.5, y, text, transform=ax.transAxes, ha="center", va="top", fontsize=FS["panel"])
def save(fig, path):
    fig.savefig(path + ".png", dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(path + ".pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
