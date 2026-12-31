# -*- coding: utf-8 -*-
"""
Supplementary code - unified, resumable experiment pipeline
==============================================================

One script for every experiment requested by the reviewers:

  stage "data"     : hourly grid check, out-of-service (zero) / frozen-SCADA /
                     gap flags, calendar split (train / validation / test)
  stage "hpo"      : Optuna (TPE) tuning with the same number of trials for every deep model
                     (same objective: validation MAE in original units, 24 steps)
  stage "final"    : best configuration x encoders {24,48,72} x seeds
  stage "baseline" : persistence and seasonal-naive (24 h, 168 h) forecasts
  stage "eval"     : common test windows, metrics (macro over transformers,
                     mean +/- std over seeds), per-step, per-month/season,
                     peak-load analysis, Diebold-Mariano tests on
                     non-overlapping daily origins, computational cost
  stage "all"      : everything above in order

Every stage is resumable: finished trials / runs are skipped when the script
is started again.

Usage (Anaconda prompt, in the folder that contains this file):

    python forecast_pipeline.py --data Transformer.xlsx --smoke      # 5-10 min test
    python forecast_pipeline.py --data Transformer.xlsx --stage all  # full run

All models receive IDENTICAL inputs:
  past      : normalised load + 6 cyclical features (hour/day/month sin, cos)
  future    : the same 6 cyclical features for the 24 forecast hours
  static    : transformer identity (learned embedding)
(N-BEATS is univariate by design and receives only the past load.)
All deep models are trained with the same loss (MAE / L1), the same optimiser
(Adam, no LR scheduler), the same batch size, gradient clipping, early
stopping rule and target scaling (per-transformer z-score fitted on the training
period only). All models except the LSTM encoder-decoder produce the 24 forecast
steps directly; the LSTM decoder generates them recursively.
"""

import argparse
import json
import math
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
import torch.nn.functional as F
import lightning.pytorch as pl
from lightning.pytorch.callbacks import Callback, EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger

from pytorch_forecasting import (
    TimeSeriesDataSet,
    TemporalFusionTransformer,
    RecurrentNetwork,
    NBeats,
)
from pytorch_forecasting.data import GroupNormalizer
from pytorch_forecasting.metrics import MAE

import optuna

# =============================================================================
# 1. CONFIGURATION  (edit here if needed)
# =============================================================================

CFG = dict(
    # ---- data -------------------------------------------------------------
    time_col="Time",
    train_end="2017-06-30 23:00:00",   # train   : start .. train_end
    val_end="2017-12-31 23:00:00",     # validation: train_end .. val_end
                                       # test    : val_end .. end of data (2018)
    frozen_min_run=3,      # >= this many identical consecutive non-zero values
                           # -> values after the first one are flagged as frozen
    zero_eps=1e-6,         # |load| <= eps -> out of service / not energised

    # ---- forecasting setup --------------------------------------------------
    encoders=[24, 48, 72],
    prediction_length=24,
    horizons=[6, 12, 24],
    hpo_encoder=48,

    # ---- training (identical for all deep models) ---------------------------
    batch_size=64,
    gradient_clip_val=0.1,
    final_max_epochs=30,
    final_patience=5,
    seeds=[42, 123, 2024],

    # ---- hyper-parameter optimisation (equal budget) ------------------------
    hpo_trials=20,
    hpo_max_epochs=12,
    hpo_patience=3,
    hpo_train_fraction=0.30,   # fraction of training batches per epoch in HPO
    hpo_sampler_seed=42,

    models=["TFT", "LSTM", "TCN", "Informer", "Autoformer", "LSTNet", "NBEATS"],
)

SMOKE = dict(
    hpo_trials=2, hpo_max_epochs=1, hpo_train_fraction=0.02,
    final_max_epochs=1, seeds=[42], limit_val=0.05,
)

KNOWN_REALS = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos"]
TARGET = "load"
GROUP = "trafo_id"
TIDX = "time_idx"


def log(msg):
    print(time.strftime("[%H:%M:%S] "), msg, flush=True)


# =============================================================================
# 2. DATA: hourly grid, flags, features, split
# =============================================================================

def load_and_prepare(data_path, out_dir):
    """Read Transformer.xlsx (Time + one column per transformer)."""
    tc = CFG["time_col"]
    if str(data_path).lower().endswith((".xlsx", ".xls")):
        wide = pd.read_excel(data_path)
    else:
        wide = pd.read_csv(data_path)
    wide[tc] = pd.to_datetime(wide[tc])
    wide = wide.sort_values(tc)

    long = wide.melt(id_vars=tc, var_name=GROUP, value_name=TARGET)
    long[GROUP] = long[GROUP].astype(str)
    long[TARGET] = pd.to_numeric(long[TARGET], errors="coerce")

    frames, report = [], []
    full_index = pd.date_range(long[tc].min(), long[tc].max(), freq="h")
    for g, d in long.groupby(GROUP):
        d = d.drop_duplicates(subset=tc).set_index(tc).reindex(full_index)
        d.index.name = tc
        d[GROUP] = g
        y = d[TARGET]
        is_gap = y.isna()                                   # missing timestamp / NaN
        is_zero = (~is_gap) & (y.abs() <= CFG["zero_eps"])  # out of service
        # frozen SCADA: identical consecutive non-zero values
        run_id = (y != y.shift()).cumsum()
        run_len = y.groupby(run_id).transform("size")
        pos_in_run = y.groupby(run_id).cumcount()
        is_frozen = (~is_gap) & (~is_zero) & (run_len >= CFG["frozen_min_run"]) & (pos_in_run >= 1)

        d["flag_gap"] = is_gap.astype(int)
        d["flag_zero"] = is_zero.astype(int)
        d["flag_frozen"] = is_frozen.astype(int)
        d["flag_any"] = ((is_gap | is_zero | is_frozen)).astype(int)
        # inputs need a value at every hour: forward fill gaps (flagged anyway)
        d[TARGET] = y.ffill().bfill()

        # run statistics for the report (several thresholds)
        row = dict(trafo_id=g, hours=len(d), gaps=int(is_gap.sum()),
                   zero_hours=int(is_zero.sum()),
                   zero_episodes=int(((is_zero) & (~is_zero.shift(fill_value=False))).sum()))
        for k in (2, 3, 6, 12, 24):
            fk = (~is_gap) & (~is_zero) & (run_len >= k) & (pos_in_run >= 1)
            row[f"frozen_hours_run>={k}"] = int(fk.sum())
        row["flagged_total"] = int(d["flag_any"].sum())
        row["flagged_pct"] = round(100 * d["flag_any"].mean(), 3)
        report.append(row)
        frames.append(d.reset_index())

    data = pd.concat(frames, ignore_index=True)
    t0 = data[tc].min()
    data[TIDX] = ((data[tc] - t0) / pd.Timedelta(hours=1)).round().astype(int)

    h = data[tc].dt.hour
    dw = data[tc].dt.dayofweek
    m = data[tc].dt.month - 1
    data["hour_sin"], data["hour_cos"] = np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)
    data["dow_sin"], data["dow_cos"] = np.sin(2 * np.pi * dw / 7), np.cos(2 * np.pi * dw / 7)
    data["month_sin"], data["month_cos"] = np.sin(2 * np.pi * m / 12), np.cos(2 * np.pi * m / 12)
    data = data.sort_values([GROUP, TIDX]).reset_index(drop=True)

    train_end = pd.Timestamp(CFG["train_end"])
    val_end = pd.Timestamp(CFG["val_end"])
    split = dict(
        start=str(data[tc].min()), end=str(data[tc].max()),
        train_end=str(train_end), val_end=str(val_end),
        val_start_idx=int(data.loc[data[tc] > train_end, TIDX].min()),
        test_start_idx=int(data.loc[data[tc] > val_end, TIDX].min()),
        train_end_idx=int(data.loc[data[tc] <= train_end, TIDX].max()),
        val_end_idx=int(data.loc[data[tc] <= val_end, TIDX].max()),
        max_idx=int(data[TIDX].max()),
    )
    rep = pd.DataFrame(report)
    for name, lo, hi in (("train", None, train_end), ("validation", train_end, val_end), ("test", val_end, None)):
        sel = pd.Series(True, index=data.index)
        if lo is not None:
            sel &= data[tc] > lo
        if hi is not None:
            sel &= data[tc] <= hi
        part = data[sel].groupby(GROUP)["flag_any"].agg(["size", "sum"])
        rep[f"{name}_hours"] = rep["trafo_id"].map(part["size"])
        rep[f"{name}_flagged"] = rep["trafo_id"].map(part["sum"])
    out_dir.mkdir(parents=True, exist_ok=True)
    rep.to_csv(out_dir / "data_report.csv", index=False)
    with open(out_dir / "split.json", "w") as f:
        json.dump(split, f, indent=2)
    data.to_pickle(out_dir / "data_prepared.pkl")
    log("Data prepared: %d rows, %d transformers" % (len(data), data[GROUP].nunique()))
    log("Split: " + json.dumps(split))
    print(rep.to_string(index=False))
    return data, split


def clean_start_set(data, horizon):
    """(group, first-prediction time_idx) whose next `horizon` targets are all unflagged."""
    out = []
    for g, d in data.groupby(GROUP):
        f = d["flag_any"].to_numpy()
        # number of flagged points in [t, t+horizon-1]
        c = np.concatenate([[0], np.cumsum(f)])
        n = len(f)
        bad = np.full(n, True)
        idx = np.arange(n - horizon + 1)
        bad[idx] = (c[idx + horizon] - c[idx]) > 0
        out.append(pd.DataFrame({GROUP: g, "t0": d[TIDX].to_numpy(), "clean": ~bad}))
    return pd.concat(out, ignore_index=True)


# =============================================================================
# 3. DATASETS (identical inputs for every model)
# =============================================================================

def make_datasets(data, split, encoder, univariate=False, smoke=False):
    H = CFG["prediction_length"]
    common = dict(
        time_idx=TIDX, target=TARGET, group_ids=[GROUP],
        min_encoder_length=encoder, max_encoder_length=encoder,
        min_prediction_length=H, max_prediction_length=H,
        target_normalizer=GroupNormalizer(groups=[GROUP], transformation=None),
        add_relative_time_idx=False, add_target_scales=False, add_encoder_length=False,
        allow_missing_timesteps=False,
    )
    if univariate:
        common.update(time_varying_unknown_reals=[TARGET])
    else:
        common.update(static_categoricals=[GROUP],
                      time_varying_known_reals=KNOWN_REALS,
                      time_varying_unknown_reals=[TARGET])
    cols = [GROUP, TIDX, TARGET] + KNOWN_REALS
    train_df = data[data[TIDX] <= split["train_end_idx"]][cols]
    val_df = data[data[TIDX] <= split["val_end_idx"]][cols]
    test_df = data[cols]

    train_ds = TimeSeriesDataSet(train_df, **common)
    val_ds = TimeSeriesDataSet.from_dataset(train_ds, val_df, predict=False, stop_randomization=True,
                                            min_prediction_idx=split["val_start_idx"])
    test_ds = TimeSeriesDataSet.from_dataset(train_ds, test_df, predict=False, stop_randomization=True,
                                             min_prediction_idx=split["test_start_idx"])

    clean = clean_start_set(data, H)
    clean_keys = set(zip(clean.loc[clean["clean"], GROUP], clean.loc[clean["clean"], "t0"]))

    def keep(idx):
        return np.array([(g, t) in clean_keys for g, t in zip(idx[GROUP].astype(str), idx["time_idx_first_prediction"])])

    # train / validation: only windows whose 24 targets are all valid measurements
    train_ds = train_ds.filter(keep)
    val_ds = val_ds.filter(keep)
    if smoke:
        rng = np.random.default_rng(0)
        val_ds = val_ds.filter(lambda idx: rng.random(len(idx)) < SMOKE["limit_val"])
    return train_ds, val_ds, test_ds


# =============================================================================
# 4. CUSTOM MODELS (TCN, Informer, Autoformer, LSTNet)
#    all: inputs = past (load + 6 cyclical), future 6 cyclical, transformer id
#    output: 24 normalised values -> de-normalised with the training-period
#    per-transformer mean / std (x["target_scale"]); loss = MAE in MVA.
# =============================================================================

class CustomForecaster(pl.LightningModule):
    def __init__(self, n_groups, encoder, horizon, learning_rate, id_emb=8):
        super().__init__()
        self.encoder_len, self.horizon, self.lr = encoder, horizon, learning_rate
        self.id_emb = nn.Embedding(n_groups, id_emb)
        self.loss_fn = nn.L1Loss()
        # set by attach_dataset()
        self.target_pos = None
        self.known_pos = None

    def attach_dataset(self, ds):
        reals = list(ds.reals)
        self.target_pos = reals.index(TARGET)
        self.known_pos = [reals.index(c) for c in KNOWN_REALS]

    def split_inputs(self, x):
        enc = x["encoder_cont"]
        past = torch.cat([enc[..., [self.target_pos]], enc[..., self.known_pos]], dim=-1)  # B,L,7
        fut = x["decoder_cont"][..., self.known_pos]                                        # B,H,6
        gid = x["encoder_cat"][:, 0, 0]
        return past, fut, self.id_emb(gid)

    def denorm(self, y_norm, x):
        sc = x["target_scale"]
        return y_norm * sc[:, 1:2] + sc[:, 0:1]

    def forward(self, x):
        past, fut, e = self.split_inputs(x)
        return {"prediction": self.denorm(self.net(past, fut, e), x)}

    def _step(self, batch, stage):
        x, y = batch
        pred = self(x)["prediction"]
        loss = self.loss_fn(pred, y[0])
        self.log(f"{stage}_loss", loss, on_step=False, on_epoch=True, prog_bar=False, batch_size=pred.shape[0])
        return loss

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self._step(batch, "val")

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.lr)


# ---------------------------- TCN (Bai et al., 2018) -------------------------
class Chomp(nn.Module):
    def __init__(self, s):
        super().__init__()
        self.s = s

    def forward(self, x):
        return x[:, :, :-self.s] if self.s > 0 else x


class TemporalBlock(nn.Module):
    def __init__(self, cin, cout, k, d, p):
        super().__init__()
        pad = (k - 1) * d
        self.net = nn.Sequential(
            nn.utils.parametrizations.weight_norm(nn.Conv1d(cin, cout, k, padding=pad, dilation=d)), Chomp(pad), nn.ReLU(), nn.Dropout(p),
            nn.utils.parametrizations.weight_norm(nn.Conv1d(cout, cout, k, padding=pad, dilation=d)), Chomp(pad), nn.ReLU(), nn.Dropout(p))
        self.down = nn.Conv1d(cin, cout, 1) if cin != cout else None

    def forward(self, x):
        res = x if self.down is None else self.down(x)
        return F.relu(self.net(x) + res)


class TCNNet(nn.Module):
    def __init__(self, cin, emb, H, hidden, levels, kernel, dropout):
        super().__init__()
        layers, c = [], cin + emb
        for i in range(levels):
            layers.append(TemporalBlock(c, hidden, kernel, 2 ** i, dropout))
            c = hidden
        self.tcn = nn.Sequential(*layers)
        self.head = nn.Linear(hidden + H * len(KNOWN_REALS) + emb, H)

    def forward(self, past, fut, e):
        z = torch.cat([past, e[:, None, :].expand(-1, past.shape[1], -1)], -1)
        h = self.tcn(z.transpose(1, 2))[:, :, -1]
        return self.head(torch.cat([h, fut.flatten(1), e], -1))


class TCNModel(CustomForecaster):
    def __init__(self, n_groups, encoder, horizon, learning_rate, hidden_size=64, num_levels=4,
                 kernel_size=3, dropout=0.1):
        super().__init__(n_groups, encoder, horizon, learning_rate)
        self.save_hyperparameters()
        self.net = TCNNet(1 + len(KNOWN_REALS), 8, horizon, hidden_size, num_levels, kernel_size, dropout)


# ---------------------------- LSTNet (Lai et al., 2018) ----------------------
class LSTNetNet(nn.Module):
    """CNN -> GRU, periodic recurrent-skip GRU (period p), autoregressive highway.
    The 24 steps are produced directly; future cyclical features and the
    transformer embedding enter the output layer."""

    def __init__(self, cin, emb, L, H, cnn_channels, kernel, rnn_hidden, skip_hidden, skip, highway, dropout):
        super().__init__()
        self.skip, self.highway = skip, min(highway, L)
        self.conv = nn.Conv1d(cin + emb, cnn_channels, kernel, padding="same")
        self.drop = nn.Dropout(dropout)
        self.gru = nn.GRU(cnn_channels, rnn_hidden, batch_first=True)
        self.pt = L // skip
        self.gru_skip = nn.GRU(cnn_channels, skip_hidden, batch_first=True) if self.pt > 0 else None
        out_in = rnn_hidden + (skip_hidden * skip if self.pt > 0 else 0) + H * len(KNOWN_REALS) + emb
        self.out = nn.Linear(out_in, H)
        self.ar = nn.Linear(self.highway, H)

    def forward(self, past, fut, e):
        B, L, _ = past.shape
        z = torch.cat([past, e[:, None, :].expand(-1, L, -1)], -1)
        c = self.drop(F.relu(self.conv(z.transpose(1, 2)))).transpose(1, 2)    # B,L,C
        _, h = self.gru(c)
        parts = [self.drop(h[-1])]
        if self.gru_skip is not None:
            s = c[:, -self.pt * self.skip:, :]                                  # B, pt*p, C
            s = s.reshape(B, self.pt, self.skip, -1).permute(0, 2, 1, 3)        # B, p, pt, C
            s = s.reshape(B * self.skip, self.pt, -1)
            _, hs = self.gru_skip(s)
            parts.append(self.drop(hs[-1].reshape(B, -1)))
        parts += [fut.flatten(1), e]
        y = self.out(torch.cat(parts, -1))
        return y + self.ar(past[:, -self.highway:, 0])


class LSTNetModel(CustomForecaster):
    def __init__(self, n_groups, encoder, horizon, learning_rate, cnn_channels=32, kernel_size=6,
                 rnn_hidden=64, skip_hidden=32, dropout=0.1):
        super().__init__(n_groups, encoder, horizon, learning_rate)
        self.save_hyperparameters()
        self.net = LSTNetNet(1 + len(KNOWN_REALS), 8, encoder, horizon, cnn_channels, kernel_size,
                             rnn_hidden, skip_hidden, 24, 24, dropout)


# ---------------------------- shared embedding pieces ------------------------
class PositionalEmbedding(nn.Module):
    def __init__(self, d, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d)
        pos = torch.arange(max_len).float().unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2).float() * -(math.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return self.pe[:, :x.size(1)]


class DataEmbedding(nn.Module):
    """value (token conv) + temporal (linear on cyclical features) + position + transformer id."""

    def __init__(self, c_val, d_model, emb, dropout):
        super().__init__()
        self.value = nn.Conv1d(c_val, d_model, 3, padding=1, padding_mode="circular", bias=False)
        self.temporal = nn.Linear(len(KNOWN_REALS), d_model, bias=False)
        self.ident = nn.Linear(emb, d_model, bias=False)
        self.pos = PositionalEmbedding(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, v, mark, e, use_pos=True):
        x = self.value(v.transpose(1, 2)).transpose(1, 2) + self.temporal(mark) + self.ident(e)[:, None, :]
        if use_pos:
            x = x + self.pos(x)
        return self.drop(x)


# ---------------------------- Informer (Zhou et al., 2021) -------------------
class ProbAttention(nn.Module):
    """ProbSparse self-attention (Informer, AAAI 2021)."""

    def __init__(self, mask_flag, factor, dropout):
        super().__init__()
        self.mask_flag, self.factor = mask_flag, factor
        self.drop = nn.Dropout(dropout)

    def _prob_QK(self, Q, K, sample_k, n_top):
        B, Hh, L_K, E = K.shape
        L_Q = Q.shape[2]
        K_exp = K.unsqueeze(-3).expand(B, Hh, L_Q, L_K, E)
        idx = torch.randint(L_K, (L_Q, sample_k), device=Q.device)
        K_sample = K_exp[:, :, torch.arange(L_Q, device=Q.device).unsqueeze(1), idx, :]
        QK_sample = torch.matmul(Q.unsqueeze(-2), K_sample.transpose(-2, -1)).squeeze(-2)
        M = QK_sample.max(-1)[0] - QK_sample.sum(-1) / L_K
        M_top = M.topk(n_top, sorted=False)[1]
        Q_red = Q[torch.arange(B)[:, None, None], torch.arange(Hh)[None, :, None], M_top, :]
        return torch.matmul(Q_red, K.transpose(-2, -1)), M_top

    def forward(self, q, k, v):
        # q,k,v: B, L, H, E
        B, L_Q, Hh, D = q.shape
        L_K = k.shape[1]
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        U_part = min(self.factor * int(np.ceil(np.log(L_K))), L_K)
        u = min(self.factor * int(np.ceil(np.log(L_Q))), L_Q)
        scores_top, index = self._prob_QK(q, k, U_part, u)
        scores_top = scores_top / math.sqrt(D)
        if self.mask_flag:
            context = v.cumsum(dim=-2)
            mask = torch.ones(L_Q, L_K, dtype=torch.bool, device=q.device).triu(1)
            mask = mask[None, None].expand(B, Hh, L_Q, L_K)
            mask = mask[torch.arange(B)[:, None, None], torch.arange(Hh)[None, :, None], index, :]
            scores_top = scores_top.masked_fill(mask, -np.inf)
        else:
            context = v.mean(dim=-2, keepdim=True).expand(B, Hh, L_Q, D).clone()
        attn = self.drop(torch.softmax(scores_top, dim=-1))
        context[torch.arange(B)[:, None, None], torch.arange(Hh)[None, :, None], index, :] = torch.matmul(attn, v)
        return context.transpose(1, 2).contiguous()


class FullAttention(nn.Module):
    def __init__(self, mask_flag, dropout):
        super().__init__()
        self.mask_flag = mask_flag
        self.drop = nn.Dropout(dropout)

    def forward(self, q, k, v):
        B, L, Hh, E = q.shape
        scores = torch.einsum("blhe,bshe->bhls", q, k) / math.sqrt(E)
        if self.mask_flag:
            m = torch.ones(L, k.shape[1], dtype=torch.bool, device=q.device).triu(1)
            scores = scores.masked_fill(m, -np.inf)
        a = self.drop(torch.softmax(scores, -1))
        return torch.einsum("bhls,bshd->blhd", a, v).contiguous()


class AttentionLayer(nn.Module):
    def __init__(self, inner, d_model, n_heads):
        super().__init__()
        dk = d_model // n_heads
        self.inner, self.h = inner, n_heads
        self.q, self.k, self.v = (nn.Linear(d_model, dk * n_heads) for _ in range(3))
        self.o = nn.Linear(dk * n_heads, d_model)

    def forward(self, q, k, v):
        B, L, _ = q.shape
        S = k.shape[1]
        out = self.inner(self.q(q).view(B, L, self.h, -1), self.k(k).view(B, S, self.h, -1),
                         self.v(v).view(B, S, self.h, -1))
        return self.o(out.reshape(B, L, -1))


class DistilConv(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv1d(c, c, 3, padding=1, padding_mode="circular")
        self.norm = nn.BatchNorm1d(c)
        self.pool = nn.MaxPool1d(3, stride=2, padding=1)

    def forward(self, x):
        x = self.pool(F.elu(self.norm(self.conv(x.transpose(1, 2)))))
        return x.transpose(1, 2)


class EncLayer(nn.Module):
    def __init__(self, attn, d_model, d_ff, dropout):
        super().__init__()
        self.attn = attn
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model))
        self.n1, self.n2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = self.n1(x + self.drop(self.attn(x, x, x)))
        return self.n2(x + self.drop(self.ff(x)))


class DecLayer(nn.Module):
    def __init__(self, self_attn, cross_attn, d_model, d_ff, dropout):
        super().__init__()
        self.sa, self.ca = self_attn, cross_attn
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model))
        self.n1, self.n2, self.n3 = nn.LayerNorm(d_model), nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mem):
        x = self.n1(x + self.drop(self.sa(x, x, x)))
        x = self.n2(x + self.drop(self.ca(x, mem, mem)))
        return self.n3(x + self.drop(self.ff(x)))


class InformerNet(nn.Module):
    """Informer: ProbSparse self-attention, self-attention distilling,
    generative-style decoder (start token = last L/2 encoder steps + zeros)."""

    def __init__(self, L, H, d_model, n_heads, e_layers, d_layers, d_ff, factor, dropout, emb=8):
        super().__init__()
        self.L, self.H, self.label = L, H, L // 2
        self.enc_emb = DataEmbedding(1 + len(KNOWN_REALS), d_model, emb, dropout)
        self.dec_emb = DataEmbedding(1 + len(KNOWN_REALS), d_model, emb, dropout)
        self.enc_layers = nn.ModuleList([EncLayer(AttentionLayer(ProbAttention(False, factor, dropout), d_model, n_heads),
                                                  d_model, d_ff, dropout) for _ in range(e_layers)])
        self.distil = nn.ModuleList([DistilConv(d_model) for _ in range(e_layers - 1)])
        self.enc_norm = nn.LayerNorm(d_model)
        self.dec_layers = nn.ModuleList([DecLayer(AttentionLayer(ProbAttention(True, factor, dropout), d_model, n_heads),
                                                  AttentionLayer(FullAttention(False, dropout), d_model, n_heads),
                                                  d_model, d_ff, dropout) for _ in range(d_layers)])
        self.dec_norm = nn.LayerNorm(d_model)
        self.proj = nn.Linear(d_model, 1)

    def forward(self, past, fut, e):
        x = self.enc_emb(past, past[..., 1:], e)
        for i, layer in enumerate(self.enc_layers):
            x = layer(x)
            if i < len(self.distil):
                x = self.distil[i](x)
        mem = self.enc_norm(x)
        lab = past[:, -self.label:, :]
        dec_val = torch.cat([lab[..., :1], torch.zeros_like(fut[..., :1])], 1)
        dec_mark = torch.cat([lab[..., 1:], fut], 1)
        y = self.dec_emb(torch.cat([dec_val, dec_mark], -1), dec_mark, e)
        for layer in self.dec_layers:
            y = layer(y, mem)
        return self.proj(self.dec_norm(y))[:, -self.H:, 0]


class InformerModel(CustomForecaster):
    def __init__(self, n_groups, encoder, horizon, learning_rate, d_model=64, n_heads=4, e_layers=2,
                 d_layers=1, d_ff=256, factor=5, dropout=0.1):
        super().__init__(n_groups, encoder, horizon, learning_rate)
        self.save_hyperparameters()
        self.net = InformerNet(encoder, horizon, d_model, n_heads, e_layers, d_layers, d_ff, factor, dropout)


# ---------------------------- Autoformer (Wu et al., 2021) ------------------
class MovingAvg(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.k = k
        self.avg = nn.AvgPool1d(k, stride=1, padding=0)

    def forward(self, x):
        front = x[:, :1, :].repeat(1, (self.k - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, self.k // 2, 1)
        x = torch.cat([front, x, end], 1)
        return self.avg(x.transpose(1, 2)).transpose(1, 2)


class SeriesDecomp(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.ma = MovingAvg(k)

    def forward(self, x):
        trend = self.ma(x)
        return x - trend, trend


class AutoCorrelation(nn.Module):
    """Auto-correlation mechanism with time-delay aggregation (FFT based)."""

    def __init__(self, factor, dropout):
        super().__init__()
        self.factor = factor
        self.drop = nn.Dropout(dropout)

    def forward(self, q, k, v):
        B, L, Hh, E = q.shape
        S = v.shape[1]
        if L > S:
            z = torch.zeros_like(q[:, :L - S, :])
            v, k = torch.cat([v, z], 1), torch.cat([k, z], 1)
        else:
            v, k = v[:, :L], k[:, :L]
        qf = torch.fft.rfft(q.permute(0, 2, 3, 1).contiguous(), dim=-1)
        kf = torch.fft.rfft(k.permute(0, 2, 3, 1).contiguous(), dim=-1)
        corr = torch.fft.irfft(qf * torch.conj(kf), n=L, dim=-1)           # B,H,E,L
        values = v.permute(0, 2, 3, 1).contiguous()                        # B,H,E,L
        top_k = max(1, min(L, int(self.factor * math.log(L))))
        mean_value = corr.mean(1).mean(1)                                   # B,L
        weights, delay = torch.topk(mean_value, top_k, dim=-1)              # B,k
        w = torch.softmax(weights, -1)
        init_index = torch.arange(L, device=q.device)[None, None, None, :].expand(B, Hh, E, L)
        tmp_values = values.repeat(1, 1, 1, 2)
        agg = torch.zeros_like(values)
        for i in range(top_k):
            idx = init_index + delay[:, i][:, None, None, None]
            pattern = torch.gather(tmp_values, -1, idx)
            agg = agg + pattern * w[:, i][:, None, None, None]
        return self.drop(agg).permute(0, 3, 1, 2).contiguous()             # B,L,H,E


class MyLayerNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.ln = nn.LayerNorm(d)

    def forward(self, x):
        x = self.ln(x)
        return x - x.mean(1, keepdim=True)


class AutoEncLayer(nn.Module):
    def __init__(self, attn, d_model, d_ff, ma, dropout):
        super().__init__()
        self.attn = attn
        self.c1, self.c2 = nn.Conv1d(d_model, d_ff, 1, bias=False), nn.Conv1d(d_ff, d_model, 1, bias=False)
        self.d1, self.d2 = SeriesDecomp(ma), SeriesDecomp(ma)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.drop(self.attn(x, x, x))
        x, _ = self.d1(x)
        y = self.drop(F.gelu(self.c1(x.transpose(1, 2))))
        y = self.drop(self.c2(y).transpose(1, 2))
        res, _ = self.d2(x + y)
        return res


class AutoDecLayer(nn.Module):
    def __init__(self, sa, ca, d_model, c_out, d_ff, ma, dropout):
        super().__init__()
        self.sa, self.ca = sa, ca
        self.c1, self.c2 = nn.Conv1d(d_model, d_ff, 1, bias=False), nn.Conv1d(d_ff, d_model, 1, bias=False)
        self.d1, self.d2, self.d3 = SeriesDecomp(ma), SeriesDecomp(ma), SeriesDecomp(ma)
        self.drop = nn.Dropout(dropout)
        self.proj = nn.Conv1d(d_model, c_out, 3, padding=1, padding_mode="circular", bias=False)

    def forward(self, x, mem):
        x = x + self.drop(self.sa(x, x, x))
        x, t1 = self.d1(x)
        x = x + self.drop(self.ca(x, mem, mem))
        x, t2 = self.d2(x)
        y = self.drop(F.gelu(self.c1(x.transpose(1, 2))))
        y = self.drop(self.c2(y).transpose(1, 2))
        x, t3 = self.d3(x + y)
        trend = self.proj((t1 + t2 + t3).transpose(1, 2)).transpose(1, 2)
        return x, trend


class AutoformerNet(nn.Module):
    """Autoformer: series decomposition blocks + auto-correlation, seasonal /
    trend initialisation of the decoder from the last L/2 encoder steps."""

    def __init__(self, L, H, d_model, n_heads, e_layers, d_layers, d_ff, moving_avg, factor, dropout, emb=8):
        super().__init__()
        self.L, self.H, self.label = L, H, L // 2
        self.decomp = SeriesDecomp(moving_avg)
        self.enc_emb = DataEmbedding(1 + len(KNOWN_REALS), d_model, emb, dropout)
        self.dec_emb = DataEmbedding(1, d_model, emb, dropout)
        self.enc_layers = nn.ModuleList([AutoEncLayer(AttentionLayer(AutoCorrelation(factor, dropout), d_model, n_heads),
                                                      d_model, d_ff, moving_avg, dropout) for _ in range(e_layers)])
        self.enc_norm = MyLayerNorm(d_model)
        self.dec_layers = nn.ModuleList([AutoDecLayer(AttentionLayer(AutoCorrelation(factor, dropout), d_model, n_heads),
                                                      AttentionLayer(AutoCorrelation(factor, dropout), d_model, n_heads),
                                                      d_model, 1, d_ff, moving_avg, dropout) for _ in range(d_layers)])
        self.dec_norm = MyLayerNorm(d_model)
        self.proj = nn.Linear(d_model, 1)

    def forward(self, past, fut, e):
        y_hist = past[..., :1]
        mean = y_hist.mean(1, keepdim=True).repeat(1, self.H, 1)
        seasonal, trend = self.decomp(y_hist)
        trend_init = torch.cat([trend[:, -self.label:], mean], 1)
        seas_init = torch.cat([seasonal[:, -self.label:], torch.zeros_like(mean)], 1)
        mem = self.enc_emb(past, past[..., 1:], e, use_pos=False)
        for layer in self.enc_layers:
            mem = layer(mem)
        mem = self.enc_norm(mem)
        dec_mark = torch.cat([past[:, -self.label:, 1:], fut], 1)
        x = self.dec_emb(seas_init, dec_mark, e, use_pos=False)
        trend_acc = trend_init
        for layer in self.dec_layers:
            x, t = layer(x, mem)
            trend_acc = trend_acc + t
        out = trend_acc + self.proj(self.dec_norm(x))
        return out[:, -self.H:, 0]


class AutoformerModel(CustomForecaster):
    def __init__(self, n_groups, encoder, horizon, learning_rate, d_model=64, n_heads=4, e_layers=2,
                 d_layers=1, d_ff=256, moving_avg=25, factor=1, dropout=0.1):
        super().__init__(n_groups, encoder, horizon, learning_rate)
        self.save_hyperparameters()
        self.net = AutoformerNet(encoder, horizon, d_model, n_heads, e_layers, d_layers, d_ff, moving_avg, factor, dropout)


CUSTOM = {"TCN": TCNModel, "Informer": InformerModel, "Autoformer": AutoformerModel, "LSTNet": LSTNetModel}


# =============================================================================
# 5. SEARCH SPACES (same number of trials for every model)
# =============================================================================

def suggest(trial, name):
    p = dict(learning_rate=trial.suggest_float("learning_rate", 1e-4, 3e-3, log=True),
             dropout=trial.suggest_float("dropout", 0.0, 0.3))
    if name == "TFT":
        p.update(hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
                 attention_head_size=trial.suggest_categorical("attention_head_size", [1, 2, 4]),
                 hidden_continuous_size=trial.suggest_categorical("hidden_continuous_size", [8, 16, 32]),
                 lstm_layers=trial.suggest_int("lstm_layers", 1, 2))
    elif name == "LSTM":
        p.update(hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128, 256]),
                 rnn_layers=trial.suggest_int("rnn_layers", 1, 3))
    elif name == "TCN":
        p.update(hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
                 num_levels=trial.suggest_int("num_levels", 3, 5),
                 kernel_size=trial.suggest_categorical("kernel_size", [2, 3, 5]))
    elif name == "Informer":
        p.update(d_model=trial.suggest_categorical("d_model", [32, 64, 128]),
                 n_heads=trial.suggest_categorical("n_heads", [2, 4, 8]),
                 e_layers=trial.suggest_int("e_layers", 1, 3),
                 d_ff=trial.suggest_categorical("d_ff", [128, 256, 512]),
                 factor=trial.suggest_categorical("factor", [3, 5]))
    elif name == "Autoformer":
        p.update(d_model=trial.suggest_categorical("d_model", [32, 64, 128]),
                 n_heads=trial.suggest_categorical("n_heads", [2, 4, 8]),
                 e_layers=trial.suggest_int("e_layers", 1, 3),
                 d_ff=trial.suggest_categorical("d_ff", [128, 256, 512]),
                 moving_avg=trial.suggest_categorical("moving_avg", [13, 25]))
    elif name == "LSTNet":
        p.update(cnn_channels=trial.suggest_categorical("cnn_channels", [16, 32, 64]),
                 kernel_size=trial.suggest_categorical("kernel_size", [3, 6]),
                 rnn_hidden=trial.suggest_categorical("rnn_hidden", [32, 64, 128]),
                 skip_hidden=trial.suggest_categorical("skip_hidden", [16, 32]))
    elif name == "NBEATS":
        p.update(num_blocks=trial.suggest_int("num_blocks", 2, 4),
                 num_block_layers=trial.suggest_int("num_block_layers", 2, 4),
                 width=trial.suggest_categorical("width", [128, 256, 512]))
    return p


def build_model(name, params, train_ds, encoder):
    H = CFG["prediction_length"]
    p = dict(params)
    lr, dropout = p.pop("learning_rate"), p.pop("dropout")
    common_lib = dict(learning_rate=lr, loss=MAE(), optimizer="adam", reduce_on_plateau_patience=1000,
                      logging_metrics=nn.ModuleList([]))
    if name == "TFT":
        return TemporalFusionTransformer.from_dataset(train_ds, dropout=dropout, output_size=1, **common_lib, **p)
    if name == "LSTM":
        return RecurrentNetwork.from_dataset(train_ds, cell_type="LSTM", dropout=dropout, **common_lib, **p)
    if name == "NBEATS":
        n = p.pop("num_blocks")
        return NBeats.from_dataset(train_ds, stack_types=["generic"], num_blocks=[n],
                                   num_block_layers=[p.pop("num_block_layers")], widths=[p.pop("width")],
                                   sharing=[False], expansion_coefficient_lengths=[32], dropout=dropout,
                                   weight_decay=0.0, backcast_loss_ratio=0.0, **common_lib)
    encs = getattr(train_ds, "_categorical_encoders", None) or train_ds.categorical_encoders
    n_groups = len(encs[GROUP].classes_)
    m = CUSTOM[name](n_groups, encoder, H, lr, dropout=dropout, **p)
    m.attach_dataset(train_ds)
    return m


def count_params(m):
    return int(sum(p.numel() for p in m.parameters() if p.requires_grad))


# =============================================================================
# 6. TRAINING
# =============================================================================

class PruneCallback(Callback):
    def __init__(self, trial):
        self.trial, self.pruned = trial, False

    def on_validation_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        v = trainer.callback_metrics.get("val_loss")
        if v is None:
            return
        self.trial.report(float(v), trainer.current_epoch)
        if self.trial.should_prune():
            self.pruned = True
            trainer.should_stop = True


def fit(model, train_ds, val_ds, max_epochs, patience, ckpt_dir, seed, train_fraction=1.0,
        extra_callbacks=(), logger_dir=None, smoke=False):
    pl.seed_everything(seed, workers=True)
    bs = CFG["batch_size"]
    tl = train_ds.to_dataloader(train=True, batch_size=bs, num_workers=0)
    vl = val_ds.to_dataloader(train=False, batch_size=bs * 8, num_workers=0)
    ckpt = ModelCheckpoint(dirpath=ckpt_dir, filename="best", monitor="val_loss", mode="min", save_top_k=1)
    es = EarlyStopping(monitor="val_loss", patience=patience, min_delta=1e-4, mode="min")
    logger = CSVLogger(logger_dir, name="", version="") if logger_dir else False
    trainer = pl.Trainer(max_epochs=max_epochs, accelerator="auto", devices=1,
                         gradient_clip_val=CFG["gradient_clip_val"], callbacks=[ckpt, es, *extra_callbacks],
                         logger=logger, enable_progress_bar=False, enable_model_summary=False,
                         num_sanity_val_steps=0, limit_train_batches=train_fraction, deterministic=False)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    trainer.fit(model, tl, vl)
    train_time = time.time() - t0
    info = dict(best_val_mae=float(ckpt.best_model_score) if ckpt.best_model_score is not None else np.nan,
                epochs_run=int(trainer.current_epoch), train_time_s=round(train_time, 1),
                time_per_epoch_s=round(train_time / max(1, trainer.current_epoch), 1),
                peak_gpu_mem_mb=round(torch.cuda.max_memory_allocated() / 2 ** 20, 1) if torch.cuda.is_available() else np.nan,
                best_ckpt=ckpt.best_model_path)
    return info


def load_best(name, model, path):
    state = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
    model.load_state_dict(state)
    return model


# =============================================================================
# 7. HPO STAGE
# =============================================================================

def stage_hpo(data, split, out, models, smoke):
    E = CFG["hpo_encoder"]
    hpo_dir = out / "hpo"
    hpo_dir.mkdir(parents=True, exist_ok=True)
    storage = "sqlite:///" + str((hpo_dir / "optuna.db").resolve()).replace("\\", "/")
    for name in models:
        uni = name == "NBEATS"
        train_ds, val_ds, _ = make_datasets(data, split, E, univariate=uni, smoke=smoke)
        study = optuna.create_study(study_name=f"{name}_E{E}", storage=storage, load_if_exists=True,
                                    direction="minimize",
                                    sampler=optuna.samplers.TPESampler(seed=CFG["hpo_sampler_seed"]),
                                    pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=2))
        done = [t for t in study.trials if t.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)]
        remaining = CFG["hpo_trials"] - len(done)
        log(f"HPO {name}: {len(done)} trials done, {max(0, remaining)} to go")
        if remaining <= 0:
            continue

        def objective(trial):
            params = suggest(trial, name)
            model = build_model(name, params, train_ds, E)
            cb = PruneCallback(trial)
            info = fit(model, train_ds, val_ds, CFG["hpo_max_epochs"], CFG["hpo_patience"],
                       hpo_dir / "ckpt" / f"{name}_t{trial.number}", CFG["seeds"][0],
                       train_fraction=CFG["hpo_train_fraction"], extra_callbacks=[cb], smoke=smoke)
            trial.set_user_attr("n_params", count_params(model))
            trial.set_user_attr("train_time_s", info["train_time_s"])
            trial.set_user_attr("epochs_run", info["epochs_run"])
            # remove trial checkpoint (disk space)
            try:
                os.remove(info["best_ckpt"])
            except OSError:
                pass
            if cb.pruned:
                raise optuna.TrialPruned()
            return info["best_val_mae"]

        study.optimize(objective, n_trials=remaining, gc_after_trial=True)
        log(f"HPO {name}: best val MAE {study.best_value:.4f} params {study.best_params}")

    rows, best = [], {}
    for name in models:
        study = optuna.load_study(study_name=f"{name}_E{E}", storage=storage)
        best[name] = study.best_params
        for t in study.trials:
            rows.append(dict(model=name, trial=t.number, state=t.state.name, val_mae=t.value,
                             **{f"p_{k}": v for k, v in t.params.items()}, **t.user_attrs))
    pd.DataFrame(rows).to_csv(out / "hpo_trials.csv", index=False)
    with open(out / "hpo_best_params.json", "w") as f:
        json.dump(best, f, indent=2)
    return best


# =============================================================================
# 8. FINAL TRAINING + PREDICTION
# =============================================================================

@torch.no_grad()
def predict(model, ds, smoke=False):
    model.eval()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev)
    dl = ds.to_dataloader(train=False, batch_size=512, num_workers=0)
    preds, idx, ys = [], [], []
    t0 = time.time()
    for b, (x, y) in enumerate(dl):
        x = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in x.items()}
        p = model(x)["prediction"]
        if p.dim() == 3:
            p = p[..., 0]
        preds.append(p.float().cpu().numpy())
        ys.append(y[0].float().cpu().numpy())
        idx.append(ds.x_to_index({k: (v.cpu() if torch.is_tensor(v) else v) for k, v in x.items()}))
        if smoke and b >= 3:
            break
    t = time.time() - t0
    P, Y = np.concatenate(preds), np.concatenate(ys)
    I = pd.concat(idx, ignore_index=True)
    H = P.shape[1]
    df = pd.DataFrame({GROUP: np.repeat(I[GROUP].astype(str).to_numpy(), H),
                       "t0": np.repeat(I[TIDX].to_numpy(), H),
                       "step": np.tile(np.arange(1, H + 1), len(I)),
                       "actual": Y.ravel(), "pred": P.ravel()})
    df["target_idx"] = df["t0"] + df["step"] - 1
    return df, t, len(I)


def stage_final(data, split, out, models, best, smoke):
    fin = out / "final"
    fin.mkdir(parents=True, exist_ok=True)
    cost_rows = []
    cost_file = out / "cost_final_runs.csv"
    if cost_file.exists():
        cost_rows = pd.read_csv(cost_file).to_dict("records")
    for name in models:
        uni = name == "NBEATS"
        for E in CFG["encoders"]:
            train_ds, val_ds, test_ds = make_datasets(data, split, E, univariate=uni, smoke=smoke)
            for seed in CFG["seeds"]:
                tag = f"{name}_E{E}_s{seed}"
                pred_file = fin / f"pred_{tag}.csv.gz"
                if pred_file.exists():
                    log(f"skip {tag} (done)")
                    continue
                log(f"FINAL {tag}")
                model = build_model(name, best[name], train_ds, E)
                info = fit(model, train_ds, val_ds, CFG["final_max_epochs"], CFG["final_patience"],
                           fin / "ckpt" / tag, seed, logger_dir=str(fin / "curves" / tag), smoke=smoke,
                           train_fraction=CFG["hpo_train_fraction"] if smoke else 1.0)
                model = load_best(name, model, info["best_ckpt"])
                df, t_inf, n_win = predict(model, test_ds, smoke=smoke)
                df.to_csv(pred_file, index=False, compression="gzip")
                cost_rows = [r for r in cost_rows if r.get("run") != tag]
                cost_rows.append(dict(run=tag, model=name, encoder=E, seed=seed, n_params=count_params(model),
                                      inference_s_test=round(t_inf, 2), test_windows=n_win,
                                      inference_ms_per_window=round(1000 * t_inf / max(1, n_win), 3), **info))
                pd.DataFrame(cost_rows).to_csv(cost_file, index=False)


# =============================================================================
# 9. BASELINES (persistence, seasonal naive)
# =============================================================================

def stage_baseline(data, split, out):
    H = CFG["prediction_length"]
    rows = []
    for g, d in data.groupby(GROUP):
        y = d.set_index(TIDX)[TARGET]
        starts = np.arange(split["test_start_idx"], split["max_idx"] - H + 2)
        t0 = np.repeat(starts, H)
        step = np.tile(np.arange(1, H + 1), len(starts))
        tgt = t0 + step - 1
        rows.append(pd.DataFrame({GROUP: g, "t0": t0, "step": step, "target_idx": tgt,
                                  "actual": y.reindex(tgt).to_numpy(),
                                  "Persistence": y.reindex(t0 - 1).to_numpy(),
                                  "SeasonalNaive24": y.reindex(tgt - 24).to_numpy(),
                                  "SeasonalNaive168": y.reindex(tgt - 168).to_numpy()}))
    b = pd.concat(rows, ignore_index=True)
    b.to_csv(out / "baselines_test.csv.gz", index=False, compression="gzip")
    log("Baselines written")


# =============================================================================
# 10. EVALUATION
# =============================================================================

def metrics(a, p):
    a, p = np.asarray(a, float), np.asarray(p, float)
    ok = np.isfinite(a) & np.isfinite(p)
    a, p = a[ok], p[ok]
    if len(a) == 0:
        return {}
    e = p - a
    nz = np.abs(a) > 1e-8
    return dict(MAE=np.mean(np.abs(e)), RMSE=np.sqrt(np.mean(e ** 2)),
                MAPE=100 * np.mean(np.abs(e[nz]) / np.abs(a[nz])),
                sMAPE=100 * np.mean(2 * np.abs(e) / (np.abs(a) + np.abs(p) + 1e-12)),
                R2=1 - np.sum(e ** 2) / np.sum((a - a.mean()) ** 2),
                Bias=np.mean(e), nRMSE=100 * np.sqrt(np.mean(e ** 2)) / np.mean(np.abs(a)), N=len(a))


def macro(df, by):
    """metrics per transformer, then mean over transformers."""
    rows = []
    for key, d in df.groupby(by + [GROUP]):
        rows.append(dict(zip(by + [GROUP], key if isinstance(key, tuple) else (key,)), **metrics(d["actual"], d["pred"])))
    per = pd.DataFrame(rows)
    num = [c for c in per.columns if c not in by + [GROUP]]
    agg = per.groupby(by)[num].mean().reset_index()
    agg["N"] = per.groupby(by)["N"].sum().values
    return agg, per


def dm_test(d, h=1):
    """Diebold-Mariano with Newey-West variance and HLN small-sample correction."""
    from scipy import stats
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    T = len(d)
    if T < 10:
        return np.nan, np.nan
    m = d.mean()
    lag = max(h - 1, int(np.floor(T ** (1 / 3))))
    gam = [np.sum((d[k:] - m) * (d[:T - k] - m)) / T for k in range(lag + 1)]
    var = gam[0] + 2 * sum((1 - k / (lag + 1)) * gam[k] for k in range(1, lag + 1))
    if var <= 0:
        return np.nan, np.nan
    dm = m / np.sqrt(var / T)
    hln = np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    stat = dm * hln
    p = 2 * stats.t.sf(abs(stat), df=T - 1)
    return stat, p


def stage_eval(data, split, out, models):
    fin = out / "final"
    H = CFG["prediction_length"]
    tmap = data.drop_duplicates(TIDX).set_index(TIDX)[CFG["time_col"]]
    flags = data.set_index([GROUP, TIDX])["flag_any"]

    # ---------- load all predictions ----------
    frames = []
    for f in sorted(fin.glob("pred_*.csv.gz")):
        _, name, enc, seed = f.name.replace(".csv.gz", "").split("_")
        d = pd.read_csv(f, dtype={GROUP: str})
        d["model"], d["encoder"], d["seed"] = name, int(enc[1:]), int(seed[1:])
        frames.append(d)
    pred = pd.concat(frames, ignore_index=True)
    base = pd.read_csv(out / "baselines_test.csv.gz", dtype={GROUP: str})
    for bname in ["Persistence", "SeasonalNaive24", "SeasonalNaive168"]:
        for E in CFG["encoders"]:
            b = base[[GROUP, "t0", "step", "target_idx", "actual", bname]].rename(columns={bname: "pred"})
            b["model"], b["encoder"], b["seed"] = bname, E, 0
            frames.append(b)
    pred = pd.concat(frames, ignore_index=True)

    # ---------- common windows (present for every model/encoder/seed) ----------
    win = pred.groupby(["model", "encoder", "seed"])[[GROUP, "t0"]].apply(lambda d: set(zip(d[GROUP], d["t0"])))
    common = set.intersection(*win.tolist())
    clean = clean_start_set(data, H)
    clean_keys = set(zip(clean.loc[clean["clean"], GROUP], clean.loc[clean["clean"], "t0"]))
    common_clean = common & clean_keys
    key = list(zip(pred[GROUP], pred["t0"]))
    pred["in_common"] = [k in common for k in key]
    pred["in_clean"] = [k in common_clean for k in key]
    pred = pred[pred["in_common"]].copy()
    pred["flag"] = flags.reindex(list(zip(pred[GROUP], pred["target_idx"]))).to_numpy()
    pred["time"] = tmap.reindex(pred["target_idx"]).to_numpy()
    pred["origin_hour"] = tmap.reindex(pred["t0"]).dt.hour.to_numpy()
    counts = pd.DataFrame([dict(common_windows=len(common), common_clean_windows=len(common_clean),
                                per_transformer=pd.Series([g for g, _ in common_clean]).value_counts().to_dict())])

    main = pred[pred["in_clean"]]

    # ---------- main table: horizons ----------
    res = []
    for hz in CFG["horizons"]:
        a, per = macro(main[main["step"] <= hz], ["model", "encoder", "seed"])
        a["horizon"] = hz
        per["horizon"] = hz
        res.append((a, per))
    per_seed = pd.concat([r[0] for r in res], ignore_index=True)
    by_trafo = pd.concat([r[1] for r in res], ignore_index=True)
    mcols = ["MAE", "RMSE", "MAPE", "sMAPE", "R2", "Bias", "nRMSE"]
    summ = per_seed.groupby(["model", "encoder", "horizon"])[mcols].agg(["mean", "std"])
    summ.columns = [f"{m}_{s}" for m, s in summ.columns]
    summ = summ.reset_index()

    # sensitivity: all windows / all points (no cleaning)
    sens = []
    for hz in CFG["horizons"]:
        a, _ = macro(pred[pred["step"] <= hz], ["model", "encoder", "seed"])
        a["horizon"] = hz
        sens.append(a)
    sens = pd.concat(sens).groupby(["model", "encoder", "horizon"])[mcols].mean().reset_index()

    # ---------- per step ----------
    steps, _ = macro(main, ["model", "encoder", "seed", "step"])
    steps = steps.groupby(["model", "encoder", "step"])[["MAE", "RMSE"]].agg(["mean", "std"])
    steps.columns = [f"{m}_{s}" for m, s in steps.columns]
    steps = steps.reset_index()

    # ---------- month / season (H=24) ----------
    m24 = main.copy()
    m24["month"] = pd.to_datetime(m24["time"]).dt.month
    m24["season"] = m24["month"].map({12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
                                      6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"})
    month, _ = macro(m24, ["model", "encoder", "seed", "month"])
    month = month.groupby(["model", "encoder", "month"])[mcols].mean().reset_index()
    season, _ = macro(m24, ["model", "encoder", "seed", "season"])
    season = season.groupby(["model", "encoder", "season"])[mcols].mean().reset_index()

    # ---------- peak-load analysis ----------
    trn = data[(data[TIDX] <= split["train_end_idx"]) & (data["flag_any"] == 0)]
    thr = trn.groupby(GROUP)[TARGET].quantile(0.90)
    pk = main.copy()
    pk["thr"] = pk[GROUP].map(thr)
    peak_pts = pk[pk["actual"] >= pk["thr"]]
    prow = []
    for (mname, E, s), d in peak_pts.groupby(["model", "encoder", "seed"]):
        r = dict(model=mname, encoder=E, seed=s)
        mm = []
        for g, dg in d.groupby(GROUP):
            mm.append(dict(**metrics(dg["actual"], dg["pred"]),
                           under_rate=100 * np.mean(dg["pred"] < dg["actual"]),
                           missed_exceedance=100 * np.mean(dg["pred"] < dg["thr"])))
        r.update(pd.DataFrame(mm).mean(numeric_only=True).to_dict())
        prow.append(r)
    peak = pd.DataFrame(prow).groupby(["model", "encoder"]).mean(numeric_only=True).reset_index()
    peak = peak.drop(columns=[c for c in ("R2", "MAPE", "seed") if c in peak.columns])
    # daily peak (day-ahead windows starting at 00:00)
    day = pk[pk["origin_hour"] == 0]
    drow = []
    for (mname, E, s, g, t0), d in day.groupby(["model", "encoder", "seed", GROUP, "t0"]):
        ia, ip = int(np.argmax(d["actual"].to_numpy())), int(np.argmax(d["pred"].to_numpy()))
        drow.append(dict(model=mname, encoder=E, seed=s, trafo_id=g,
                         peak_mag_err=d["pred"].max() - d["actual"].max(),
                         peak_abs_err=abs(d["pred"].max() - d["actual"].max()),
                         peak_time_err_h=abs(ia - ip)))
    dpeak = pd.DataFrame(drow)
    dpeak_s = dpeak.groupby(["model", "encoder"])[["peak_mag_err", "peak_abs_err", "peak_time_err_h"]].mean().reset_index()

    # ---------- Diebold-Mariano on non-overlapping daily origins (H=24) ----------
    dd = main[main["origin_hour"] == 0].copy()
    dd["se"] = (dd["pred"] - dd["actual"]) ** 2
    daily = dd.groupby(["model", "encoder", "seed", "t0"])["se"].mean().reset_index()       # mean over 4 trafos & 24 h
    daily = daily.groupby(["model", "encoder", "t0"])["se"].mean().reset_index()          # mean over seeds
    dmr = []
    for E in CFG["encoders"]:
        piv = daily[daily["encoder"] == E].pivot(index="t0", columns="model", values="se")
        names = list(piv.columns)
        for a_ in names:
            for b_ in names:
                if a_ >= b_:
                    continue
                st, p = dm_test(piv[a_] - piv[b_])
                dmr.append(dict(encoder=E, model_A=a_, model_B=b_, n_days=int(piv[[a_, b_]].dropna().shape[0]),
                                mean_loss_diff=float((piv[a_] - piv[b_]).mean()), DM_stat=st, p_value=p))
    dm = pd.DataFrame(dmr)

    # ---------- save ----------
    xl = out / "Revision_Results.xlsx"
    with pd.ExcelWriter(xl) as w:
        pd.read_csv(out / "data_report.csv").to_excel(w, sheet_name="Data_Report", index=False)
        pd.DataFrame([json.load(open(out / "split.json"))]).to_excel(w, sheet_name="Split", index=False)
        counts.to_excel(w, sheet_name="Window_Counts", index=False)
        if (out / "hpo_trials.csv").exists():
            pd.read_csv(out / "hpo_trials.csv").to_excel(w, sheet_name="HPO_Trials", index=False)
            bp = json.load(open(out / "hpo_best_params.json"))
            pd.DataFrame([dict(model=k, **v) for k, v in bp.items()]).to_excel(w, sheet_name="HPO_Best", index=False)
        summ.to_excel(w, sheet_name="Main_MeanStd", index=False)
        per_seed.to_excel(w, sheet_name="Main_PerSeed", index=False)
        by_trafo.to_excel(w, sheet_name="By_Transformer", index=False)
        sens.to_excel(w, sheet_name="Sensitivity_AllPoints", index=False)
        steps.to_excel(w, sheet_name="Per_Step", index=False)
        month.to_excel(w, sheet_name="By_Month_H24", index=False)
        season.to_excel(w, sheet_name="By_Season_H24", index=False)
        peak.to_excel(w, sheet_name="Peak_Points", index=False)
        dpeak_s.to_excel(w, sheet_name="Daily_Peak", index=False)
        dm.to_excel(w, sheet_name="DM_Test_Daily", index=False)
        if (out / "cost_final_runs.csv").exists():
            c = pd.read_csv(out / "cost_final_runs.csv")
            c.to_excel(w, sheet_name="Cost_Runs", index=False)
            c.groupby("model")[["n_params", "train_time_s", "epochs_run", "time_per_epoch_s",
                                "inference_ms_per_window", "peak_gpu_mem_mb"]].mean().reset_index().to_excel(w, sheet_name="Cost_Summary", index=False)
    log(f"Results written to {xl}")
    print(summ[summ["horizon"] == 24].sort_values(["encoder", "RMSE_mean"]).to_string(index=False))


# =============================================================================
# 11. MAIN
# =============================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="Transformer.xlsx")
    ap.add_argument("--out", default="revision_results")
    ap.add_argument("--stage", default="all", choices=["data", "hpo", "final", "baseline", "eval", "all"])
    ap.add_argument("--models", default=",".join(CFG["models"]))
    ap.add_argument("--smoke", action="store_true", help="quick end-to-end test (minutes)")
    a = ap.parse_args()

    out = Path(a.out + ("_SMOKE" if a.smoke else ""))
    models = [m.strip() for m in a.models.split(",") if m.strip()]
    if a.smoke:
        CFG.update({k: v for k, v in SMOKE.items() if k in CFG})
    log(f"torch {torch.__version__} | cuda {torch.cuda.is_available()} | output {out.resolve()}")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "config_used.json", "w") as f:
        json.dump(CFG, f, indent=2)

    if a.stage in ("data", "all") or not (out / "data_prepared.pkl").exists():
        data, split = load_and_prepare(a.data, out)
    else:
        data = pd.read_pickle(out / "data_prepared.pkl")
        split = json.load(open(out / "split.json"))
    if a.stage == "data":
        return
    if a.stage in ("hpo", "all"):
        best = stage_hpo(data, split, out, models, a.smoke)
    if a.stage in ("final", "all"):
        best = json.load(open(out / "hpo_best_params.json"))
        stage_final(data, split, out, models, best, a.smoke)
    if a.stage in ("baseline", "all"):
        stage_baseline(data, split, out)
    if a.stage in ("eval", "all"):
        stage_eval(data, split, out, models)


if __name__ == "__main__":
    main()
