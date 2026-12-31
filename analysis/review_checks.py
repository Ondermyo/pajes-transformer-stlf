"""Additional analyses requested in the second review round (encoder = 48 h, horizon = 24 h).

Reads the outputs of pipeline/forecast_pipeline.py and writes CSV files to OUT_DIR:
  dm_359days.csv, dm_330days.csv   Diebold-Mariano tests on the 359 available and the 330 balanced days
  clean_vs_all.csv                 24-h RMSE on clean windows vs all points (Table 11)
  season_rmse.csv, month_rmse.csv  RMSE of each model by season and month (clean windows)
  threshold_robustness.csv         high-load metrics under six alternative thresholds
  learning_curves.csv, training_summary.csv  per-epoch training/validation MAE and summary

Usage: RESULTS_DIR=revision_results OUT_DIR=results/round2 python analysis/review_checks.py
"""
import glob, json, os
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

RD = os.environ.get("RESULTS_DIR", "revision_results")
OUT = os.environ.get("OUT_DIR", "results/round2")
os.makedirs(OUT, exist_ok=True)
H = 24
DL = ["TFT", "LSTM", "TCN", "Informer", "Autoformer", "LSTNet", "NBEATS"]
REF = ["SeasonalNaive24", "SeasonalNaive168", "Persistence"]
DT = {"trafo_id": np.int16, "t0": np.int32, "step": np.int8, "target_idx": np.int32,
      "actual": np.float32, "pred": np.float32}

# ---------------------------------------------------------------- data and flags
data = pd.read_pickle(f"{RD}/data_prepared.pkl")
split = json.load(open(f"{RD}/split.json"))
data["tr"] = data["trafo_id"].astype(int)
fl = data.set_index(data.tr * 100000 + data.time_idx)[["flag_any", "flag_gap", "flag_zero", "flag_frozen"]]
tmap = data.drop_duplicates("time_idx").set_index("time_idx")["Time"]
clean = []
for g, d in data.groupby("tr"):
    f = d.flag_any.to_numpy(); ti = d.time_idx.to_numpy(); c = np.concatenate([[0], np.cumsum(f)])
    i = np.arange(len(f) - H + 1); clean.append(g * 100000 + ti[i][(c[i + H] - c[i]) == 0])
clean = np.concatenate(clean)

# ---------------------------------------------------------------- predictions (E = 48)
frames = {}
for f in sorted(glob.glob(f"{RD}/pred/pred_*_E48_*.csv.gz")):
    name = os.path.basename(f).split("_")[1]; seed = int(f.split("_s")[-1].split(".")[0])
    frames[(name, seed)] = pd.read_csv(f, dtype=DT)
base = pd.read_csv(f"{RD}/pred/baselines_test.csv.gz")
for b in REF:
    frames[(b, 0)] = base[["trafo_id", "t0", "step", "target_idx", "actual", b]].rename(columns={b: "pred"}).astype(DT)
common = None
for d in frames.values():
    k = np.unique(d.trafo_id.astype(np.int64) * 100000 + d.t0)
    common = k if common is None else np.intersect1d(common, k)
parts = []
for (n, s), d in frames.items():
    d = d[np.isin(d.trafo_id.astype(np.int64) * 100000 + d.t0, common)].copy()
    d["model"], d["seed"] = n, s
    parts.append(d)
p = pd.concat(parts, ignore_index=True); del frames, parts
p["clean"] = np.isin(p.trafo_id.astype(np.int64) * 100000 + p.t0, clean)
fv = fl.reindex((p.trafo_id.astype(np.int64) * 100000 + p.target_idx).to_numpy()).to_numpy()
for i, c in enumerate(fl.columns):
    p[c] = fv[:, i].astype(np.int8)
p["month"] = tmap.reindex(p.target_idx).dt.month.to_numpy().astype(np.int8)
p["origin_hour"] = tmap.reindex(p.t0).dt.hour.to_numpy().astype(np.int8)
p["e2"] = ((p.pred - p.actual) ** 2).astype(np.float32)
p["model"] = p["model"].astype("category")
p = p.drop(columns=["step", "target_idx"])
print("common windows:", len(common), " clean:", int(np.isin(common, clean).sum()))

def rmse(sub, by):  # RMSE per transformer, then mean over transformers
    return (sub.groupby(by + ["trafo_id"], observed=True).e2.mean() ** 0.5).groupby(by).mean()

# ---------------------------------------------------------------- Diebold-Mariano
def dm_test(d, h=1):
    d = np.asarray(d, float); d = d[np.isfinite(d)]; T = len(d); m = d.mean()
    lag = max(h - 1, int(np.floor(T ** (1 / 3))))
    gam = [np.sum((d[k:] - m) * (d[:T - k] - m)) / T for k in range(lag + 1)]
    var = gam[0] + 2 * sum((1 - k / (lag + 1)) * gam[k] for k in range(1, lag + 1))
    st = m / np.sqrt(var / T) * np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    return st, 2 * stats.t.sf(abs(st), df=T - 1)

dd = p.loc[p.clean & (p.origin_hour == 0) & p.model.isin(DL + ["SeasonalNaive24"]), ["model", "seed", "t0", "trafo_id", "e2"]].copy()
dd["model"] = dd.model.astype(str)
ntr = dd[dd.model == "TFT"].groupby("t0").trafo_id.nunique()
print("day-ahead origins with a clean window:", len(ntr), "| transformers per day:", ntr.value_counts().to_dict())
full_days = ntr[ntr == 4].index
for label, sub in (("359days", dd), ("330days", dd[dd.t0.isin(full_days)])):
    daily = sub.groupby(["model", "seed", "t0"]).e2.mean().groupby(["model", "t0"]).mean()
    piv = daily.unstack("model")
    rows = []
    for i, a in enumerate(DL):
        for b in DL[i + 1:] + ["SeasonalNaive24"]:
            st, pv = dm_test(piv[a] - piv[b])
            rows.append(dict(model_A=a, model_B=b, n_days=int(piv[[a, b]].dropna().shape[0]),
                             mean_loss_diff=float((piv[a] - piv[b]).mean()), DM_stat=st, p_value=pv))
    r = pd.DataFrame(rows)
    pair = r.model_B != "SeasonalNaive24"
    r.loc[pair, "p_holm"] = multipletests(r.loc[pair, "p_value"], method="holm")[1]
    r.to_csv(f"{OUT}/dm_{label}.csv", index=False)
    print(label, "smallest Holm-adjusted p:", round(r.p_holm.min(), 3))

# ---------------------------------------------------------------- clean windows vs all points
order = DL + REF
cl, al = rmse(p[p.clean], ["model", "seed"]), rmse(p, ["model", "seed"])
t = pd.DataFrame({"rmse_clean_mean": cl.groupby("model").mean(), "rmse_clean_std": cl.groupby("model").std(),
                  "rmse_all_mean": al.groupby("model").mean(), "rmse_all_std": al.groupby("model").std()}).reindex(order)
t["increase_pct"] = 100 * (t.rmse_all_mean / t.rmse_clean_mean - 1)
t["rank_clean"], t["rank_all"] = t.rmse_clean_mean.rank(), t.rmse_all_mean.rank()
t["rmse_all_without_gap_hours"] = rmse(p[p.flag_gap == 0], ["model", "seed"]).groupby("model").mean()
t["rmse_flagged_values_only"] = rmse(p[p.flag_any == 1], ["model", "seed"]).groupby("model").mean()
t.to_csv(f"{OUT}/clean_vs_all.csv")
one = p[(p.model == "TFT") & (p.seed == 42)]
print("target values:", len(one), "flagged:", one[["flag_any", "flag_gap", "flag_zero", "flag_frozen"]].sum().to_dict())

# ---------------------------------------------------------------- season / month
c = p.loc[p.clean, ["model", "seed", "trafo_id", "month", "e2"]].copy()
c["season"] = c.month.map({12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
                     6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"})
rmse(c, ["model", "seed", "season"]).groupby(["model", "season"]).mean().unstack()[
    ["Winter", "Spring", "Summer", "Autumn"]].reindex(order).to_csv(f"{OUT}/season_rmse.csv")
rmse(c, ["model", "seed", "month"]).groupby(["model", "month"]).mean().unstack().reindex(order).to_csv(f"{OUT}/month_rmse.csv")

# ---------------------------------------------------------------- high-load threshold robustness
ok = data[data.flag_any == 0]
tr_ = ok[ok.time_idx <= split["train_end_idx"]]; tv_ = ok[ok.time_idx <= split["val_end_idx"]]
te_ = ok[ok.time_idx >= split["test_start_idx"]]
last12 = ok[(ok.Time >= "2017-01-01") & (ok.time_idx <= split["val_end_idx"])]
TH = {"P90_train (main)": tr_.groupby("tr").load.quantile(.90), "P85_train": tr_.groupby("tr").load.quantile(.85),
      "P95_train": tr_.groupby("tr").load.quantile(.95), "P90_train+val": tv_.groupby("tr").load.quantile(.90),
      "P90_2017": last12.groupby("tr").load.quantile(.90), "P90_test_year (oracle)": te_.groupby("tr").load.quantile(.90)}
pd.DataFrame(TH).to_csv(f"{OUT}/threshold_values.csv")
hm = p.loc[p.clean & p.model.isin(DL + ["SeasonalNaive24"]), ["model", "seed", "trafo_id", "actual", "pred"]].copy()
hm["model"] = hm.model.astype(str)
del c
rows = []
for name, th in TH.items():
    hm["thr"] = hm.trafo_id.astype(int).map(th)
    x = hm[hm.actual >= hm.thr]
    g = x.groupby(["model", "seed", "trafo_id"]).apply(lambda d: pd.Series(dict(
        RMSE=np.sqrt(((d.pred - d.actual) ** 2).mean()), Bias=(d.pred - d.actual).mean(),
        under_forecast_pct=100 * (d.pred < d.actual).mean(), missed_exceedance_pct=100 * (d.pred < d.thr).mean())),
        include_groups=False)
    g = g.groupby(["model", "seed"]).mean().groupby("model").mean()
    share = 100 * (hm[(hm.model == "TFT") & (hm.seed == 42)].eval("actual >= thr")).mean()
    for mod, r in g.iterrows():
        rows.append(dict(threshold=name, share_of_clean_test_hours_pct=share, model=mod, **r.to_dict()))
pd.DataFrame(rows).to_csv(f"{OUT}/threshold_robustness.csv", index=False)

# ---------------------------------------------------------------- learning curves
CD = os.environ.get("CURVES_DIR", f"{RD}/curves")
cur, summ = [], []
for mname in DL:
    for s in (42, 123, 2024):
        f = f"{CD}/{mname}_E48_s{s}/metrics.csv"
        if not os.path.exists(f):
            continue
        cv = pd.read_csv(f)
        tcol = "train_loss_epoch" if "train_loss_epoch" in cv else "train_loss"
        v = cv.dropna(subset=["val_loss"]).groupby("epoch").val_loss.last()
        tl = cv.dropna(subset=[tcol]).groupby("epoch")[tcol].last()
        d = pd.DataFrame({"train": tl, "val": v}); d["model"], d["seed"] = mname, s
        cur.append(d.reset_index())
        be = int(v.idxmin())
        summ.append(dict(model=mname, seed=s, best_epoch=be + 1, stop_epoch=int(v.index.max()) + 1, val_mae_min=v.min(),
                         val_rise_after_best_pct=100 * (v.iloc[-1] / v.min() - 1),
                         train_drop_after_best_pct=100 * (1 - tl.iloc[-1] / tl.get(be, np.nan)),
                         val_reduction_first_to_best_pct=100 * (1 - v.min() / v.iloc[0]),
                         gap_at_best=v.min() - tl.get(be, np.nan)))
if cur:
    pd.concat(cur).to_csv(f"{OUT}/learning_curves.csv", index=False)
    pd.DataFrame(summ).to_csv(f"{OUT}/training_summary.csv", index=False)
print("done ->", OUT)
