Measured Polarization Cycle-Robust Forecasting
=============================================

This package contains the source code accompanying the paper:

"Measured polarization cycle robust forecasting with train-only variable selection"

submitted to Computer Physics Communications.

The code implements cycle-aware time-series forecasting of measured polarization
using train-only variable selection and recurrent neural network models.

1. System Requirements
----------------------
- Python >= 3.8
- NumPy
- Pandas
- Scikit-learn
- TensorFlow / Keras
- Matplotlib

(Tested on Windows 10 and Ubuntu 20.04)

2.Directory Structure
----------------------
The package is organized as follows:

from __future__ import annotations
import os, math, warnings
from math import erf
from typing import List, Dict, Tuple
import numpy as np
import pandas as pd

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, ConcatDataset, WeightedRandomSampler
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch  # for better diagram boxes

# ------------------------------
# 0) Repro & device
# ------------------------------
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SHOW_PLOTS = True
RESULTS_DIR = "results"
TUNING_DIR  = os.path.join(RESULTS_DIR, "tuning")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(TUNING_DIR, exist_ok=True)

# ------------------------------
# Utils: dirs + multi-format export
# ------------------------------
def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def safe_name(s: str) -> str:
    bad = '/\\:*?"<>|'
    for ch in bad: s = s.replace(ch, "_")
    return s.replace(" ", "_")

def _export_multiformat(fig, basepath_no_ext: str):
    for ext in ("png","svg","pdf","tiff"):
        out = f"{basepath_no_ext}.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"[saved] {out}")

def show_and_save(fig, fname: str):
    ensure_dir(RESULTS_DIR)
    base = os.path.join(RESULTS_DIR, os.path.splitext(fname)[0])
    _export_multiformat(fig, base)
    if SHOW_PLOTS:
        try: plt.show()
        except Exception: pass
    plt.close(fig)

def show_and_save_tuning(fig, fname: str):
    ensure_dir(TUNING_DIR)
    base = os.path.join(TUNING_DIR, os.path.splitext(fname)[0])
    _export_multiformat(fig, base)
    if SHOW_PLOTS:
        try: plt.show()
        except Exception: pass
    plt.close(fig)

def use_pub_style():
    plt.rcParams.update({
        "figure.facecolor":"white",
        "savefig.bbox":"tight",
        "figure.dpi":150,
        "axes.grid": True,
        "grid.alpha": 0.35,
        "axes.spines.top": False,
        "axes.spines.right": False
    })

# ------------------------------
# 1) Load + rename + cycle split
# ------------------------------
DATA_PATH = "/content/phy data.xlsx"
if not os.path.exists(DATA_PATH):
    alt = "phy data.xlsx"
    if os.path.exists(alt):
        DATA_PATH = alt

def load_and_prepare(path: str) -> pd.DataFrame:
    df = pd.read_excel(path)
    df.columns = [c.strip() for c in df.columns]
    df.rename(columns={
        'Time (ms)': 'Time',
        'Capacitance (µF)': 'Capacitance',
        'Dielectric Constant': 'Dielectric Constant',
        'Instantaneous Current (mA)': 'Instantaneous Current',
        'Drive Voltage': 'Drive Voltage',
        'Measured Polarization (µC/cm2)': 'Measured Polarization',
    }, inplace=True)

    required = ['Time','Capacitance','Dielectric Constant',
                'Instantaneous Current','Drive Voltage','Measured Polarization']
    miss = [c for c in required if c not in df.columns]
    if miss:
        raise ValueError(f"Missing required columns: {miss}")

    drop_norm = [c for c in df.columns if "Normalized Capacitance" in c]
    if drop_norm:
        df = df.drop(columns=drop_norm)

    return df.sort_values('Time').reset_index(drop=True)

def get_cycles(df: pd.DataFrame):
    c1 = df[(df['Time'] >= 0)     & (df['Time'] <= 2.515)].copy().reset_index(drop=True)
    c2 = df[(df['Time'] >= 2.52)  & (df['Time'] <= 7.505)].copy().reset_index(drop=True)
    c3 = df[(df['Time'] >= 7.51)  & (df['Time'] <= 10.0)].copy().reset_index(drop=True)
    return c1, c2, c3

def split_80_20(cyc: pd.DataFrame):
    n = len(cyc)
    idx = int(0.8 * n)
    return cyc.iloc[:idx].reset_index(drop=True), cyc.iloc[idx:].reset_index(drop=True)

# ------------------------------
# 2) Train/Test split PLOTS (combined across cycles)
# ------------------------------
def plot_cycle_splits(df: pd.DataFrame):
    use_pub_style()
    group1 = ['Capacitance','Dielectric Constant','Instantaneous Current']
    group2 = ['Drive Voltage','Measured Polarization']
    c1, c2, c3 = get_cycles(df)

    def one_var_plot(var: str):
        tr1, te1 = split_80_20(c1[['Time',var]])
        tr2, te2 = split_80_20(c2[['Time',var]])
        tr3, te3 = split_80_20(c3[['Time',var]])

        fig = plt.figure(figsize=(12,4)); ax = plt.gca()
        ax.plot(tr1['Time'], tr1[var], label='Train C1')
        ax.plot(te1['Time'], te1[var], label='Test C1')
        ax.plot(tr2['Time'], tr2[var], '--', label='Train C2')
        ax.plot(te2['Time'], te2[var], '--', label='Test C2')
        ax.plot(tr3['Time'], tr3[var], '-.', label='Train C3')
        ax.plot(te3['Time'], te3[var], '-.', label='Test C3')
        ax.set_xlabel('Time (ms)'); ax.set_ylabel(var); ax.set_title(f'Train/Test Split — {var}')
        ax.legend(ncol=3, fontsize=9)
        show_and_save(fig, f"split_{safe_name(var)}.png")

    for v in group1: one_var_plot(v)

    fig, axs = plt.subplots(2,1, figsize=(14,8), sharex=True)
    for i, var in enumerate(group2):
        tr1, te1 = split_80_20(c1[['Time',var]])
        tr2, te2 = split_80_20(c2[['Time',var]])
        tr3, te3 = split_80_20(c3[['Time',var]])
        axs[i].plot(tr1['Time'], tr1[var], label='Train C1')
        axs[i].plot(te1['Time'], te1[var], label='Test C1')
        axs[i].plot(tr2['Time'], tr2[var], '--', label='Train C2')
        axs[i].plot(te2['Time'], te2[var], '--', label='Test C2')
        axs[i].plot(tr3['Time'], tr3[var], '-.', label='Train C3')
        axs[i].plot(te3['Time'], te3[var], '-.', label='Test C3')
        axs[i].set_ylabel(var); axs[i].set_title(f'{var} — Train/Test Cycles')
        axs[i].legend(ncol=3, fontsize=9)
    axs[1].set_xlabel('Time (ms)')
    plt.tight_layout(); show_and_save(fig, "split_group2_DriveVoltage_MeasuredPolarization.png")

# ------------------------------
# 3) Feature engineering + target lags/rollings
# ------------------------------
def make_voltage_features(
    df: pd.DataFrame,
    time_col="Time",
    v_col="Drive Voltage",
    lags=[1,2,3,5,7,10],
    windows=[3,5,7,11]
) -> pd.DataFrame:
    d = df.copy().sort_values(time_col).reset_index(drop=True)
    d["dV"] = d[v_col].diff()
    dt = d[time_col].diff().replace(0, np.nan)
    d["dVdt"] = d["dV"] / dt
    for k in lags:
        d[f"V_lag{k}"] = d[v_col].shift(k)
    for w in windows:
        d[f"V_ma{w}"]  = d[v_col].rolling(w, min_periods=1).mean()
        d[f"V_std{w}"] = d[v_col].rolling(w, min_periods=1).std().fillna(0.0)
        d[f"V_rms{w}"] = d[v_col].rolling(w, min_periods=1).apply(
            lambda x: float(np.sqrt(np.mean(np.square(x)))), raw=True
        )
    t = d[time_col].values.astype(float)
    t_norm = (t - np.nanmin(t)) / max(1e-9, (np.nanmax(t) - np.nanmin(t)))
    for p in [1,2,3]:
        d[f"sin{p}"] = np.sin(2*math.pi*p*t_norm)
        d[f"cos{p}"] = np.cos(2*math.pi*p*t_norm)
    v = d[v_col].values
    v_std = (v - np.nanmean(v)) / (np.nanstd(v) + 1e-9)
    d["phase_proxy"] = np.arctan2(np.gradient(v_std), v_std)
    return d.dropna().reset_index(drop=True)

def add_target_lags(df: pd.DataFrame, targets: List[str], K: int = 8) -> pd.DataFrame:
    d = df.copy()
    for t in targets:
        for k in range(1, K+1):
            d[f"{t}_lag{k}"] = d[t].shift(k)
    dt = d["Time"].diff().replace(0, np.nan)
    for t in targets:
        d[f"d{t}"] = d[t].diff()
        d[f"d{t}dt"] = d[f"d{t}"] / dt
    return d.dropna().reset_index(drop=True)

def add_target_rolling(df: pd.DataFrame, targets, windows=(3,5,7)) -> pd.DataFrame:
    d = df.copy()
    for t in targets:
        for w in windows:
            d[f"{t}_ma{w}"]  = d[t].rolling(w, min_periods=1).mean()
            d[f"{t}_std{w}"] = d[t].rolling(w, min_periods=1).std().fillna(0.0)
            d[f"{t}_rms{w}"] = d[t].rolling(w, min_periods=1).apply(
                lambda x: float(np.sqrt(np.mean(np.square(x)))), raw=True
            )
    return d.dropna().reset_index(drop=True)

# ------------------------------
# 4) Windowed dataset
# ------------------------------
class WindowConf:
    def __init__(self, input_len=24, pred_len=1):
        self.input_len = input_len
        self.pred_len = pred_len

class SeqDataset(Dataset):
    def __init__(self, df: pd.DataFrame, feature_cols: List[str], target_cols: List[str], wc: WindowConf):
        self.feature_cols = feature_cols
        self.target_cols  = target_cols
        self.X = df[feature_cols].values.astype(np.float32)
        self.Y = df[target_cols].values.astype(np.float32)
        self.wc = wc
    def __len__(self):
        return max(0, len(self.X) - self.wc.input_len - self.wc.pred_len + 1)
    def __getitem__(self, idx: int):
        L, H = self.wc.input_len, self.wc.pred_len
        x = self.X[idx: idx+L]
        y = self.Y[idx+L: idx+L+H]
        return torch.from_numpy(x), torch.from_numpy(y)

# ------------------------------
# 5) Tiny TFT-style selector
# ------------------------------
class GRN(nn.Module):
    def __init__(self, d_in, d_hidden):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.elu = nn.ELU()
        self.fc2 = nn.Linear(d_hidden, d_in)
        self.gate = nn.GLU()
        self.norm = nn.LayerNorm(d_in)
    def forward(self, x):
        h = self.fc2(self.elu(self.fc1(x)))
        h = self.gate(torch.cat([h,h], dim=-1))
        return self.norm(h + x)

class VariableSelection(nn.Module):
    def __init__(self, num_features: int, d_model: int):
        super().__init__()
        self.proj   = nn.Linear(num_features, d_model)
        self.grn    = GRN(d_model, d_model)
        self.scorer = nn.Linear(d_model, num_features)
    def forward(self, x):
        z = self.proj(x); z = self.grn(z)
        logits = self.scorer(z.mean(dim=1))
        return torch.softmax(logits, dim=-1)

class SelectorHead(nn.Module):
    def __init__(self, d_in, d_hidden, d_out, p=0.15):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(d_in, d_hidden), nn.GELU(),
            nn.Dropout(p),
            nn.Linear(d_hidden, d_hidden), nn.GELU(),
            nn.Dropout(p),
            nn.Linear(d_hidden, d_out)
        )
    def forward(self, x):
        return self.mlp(x[:, -1, :])

class TinyTFTSelector(nn.Module):
    def __init__(self, num_features, d_model, d_hidden, num_targets):
        super().__init__()
        self.vsn  = VariableSelection(num_features, d_model)
        self.head = SelectorHead(num_features, d_hidden, num_targets, p=0.15)
        self._log_sigma = nn.Parameter(torch.zeros(num_targets))  # unused here
    def forward(self, x):
        w = self.vsn(x)
        xw = x * w.unsqueeze(1)
        yhat = self.head(xw)
        return yhat, w

# ------------------------------
# 6) CNN-BiLSTM with MP identity-skip residual
# ------------------------------
class SEBlock(nn.Module):
    def __init__(self, channels, r=8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(channels, max(1, channels//r)),
            nn.GELU(),
            nn.Linear(max(1, channels//r), channels),
            nn.Sigmoid()
        )
    def forward(self, x):
        s = self.fc(x).unsqueeze(-1)
        return x * s

class MSConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, drop=0.15):
        super().__init__()
        c1 = out_ch // 3
        c2 = out_ch // 3
        c3 = out_ch - c1 - c2
        self.b1 = nn.Conv1d(in_ch, c1, kernel_size=1, padding=0, dilation=1)
        self.b3 = nn.Conv1d(in_ch, c2, kernel_size=3, padding=1, dilation=1)
        self.bd = nn.Conv1d(in_ch, c3, kernel_size=3, padding=2, dilation=2)
        self.bn = nn.BatchNorm1d(out_ch)
        self.act = nn.GELU()
        self.do = nn.Dropout(drop)
        self.se = SEBlock(out_ch, r=8)
    def forward(self, x):
        y = torch.cat([self.b1(x), self.b3(x), self.bd(x)], dim=1)
        y = self.act(self.bn(y)); y = self.se(y)
        return self.do(y)

class CNNBiLSTM(nn.Module):
    def __init__(
        self,
        d_in: int,
        d_cnn: int = 64,
        cnn_layers: int = 3,
        d_hidden: int = 96,
        targets: List[str] = (),
        rnn_layers: int = 2,
        rnn_dropout: float = 0.10,
        head_dropout: float = 0.20,
        feature_names: List[str] = None,
        mp_resid_anchors: List[str] = None,
        use_mp_identity_skip: bool = True,
        mp_skip_feature_name: str = "Measured Polarization_lag1",
        mp_skip_affine: Tuple[float,float] = (1.0, 0.0)
    ):
        super().__init__()
        blocks = []; ch_in = d_in
        for _ in range(cnn_layers):
            blocks.append(MSConvBlock(ch_in, d_cnn, drop=0.15))
            ch_in = d_cnn
        self.cnn = nn.Sequential(*blocks)

        do = 0.0 if rnn_layers == 1 else rnn_dropout
        self.lstm = nn.LSTM(input_size=d_cnn, hidden_size=d_hidden,
                            num_layers=rnn_layers, batch_first=True,
                            dropout=do, bidirectional=True)

        out_dim = d_hidden * 2
        self.proj = nn.Sequential(nn.Linear(out_dim, d_hidden), nn.GELU(), nn.Dropout(head_dropout))

        self.targets = list(targets)
        self.heads = nn.ModuleDict()
        for t in self.targets:
            if t == "Measured Polarization":
                self.heads[t] = nn.Sequential(
                    nn.Linear(d_hidden, d_hidden), nn.GELU(), nn.Dropout(head_dropout),
                    nn.Linear(d_hidden, d_hidden), nn.GELU(), nn.Dropout(head_dropout),
                    nn.Linear(d_hidden, 1)
                )
            else:
                self.heads[t] = nn.Sequential(
                    nn.Linear(d_hidden, d_hidden), nn.GELU(), nn.Dropout(head_dropout),
                    nn.Linear(d_hidden, 1)
                )

        self.feature_names = feature_names or []
        self.feat_index = {n:i for i,n in enumerate(self.feature_names)}
        anchors = mp_resid_anchors or []
        self.anchor_idxs = [self.feat_index[a] for a in anchors if a in self.feat_index]
        self.mp_residual = nn.Sequential(
            nn.Linear(d_hidden + max(1, len(self.anchor_idxs)), d_hidden),
            nn.GELU(), nn.Dropout(head_dropout),
            nn.Linear(d_hidden, 1)
        )

        self.idx_dmpdt = self.feat_index.get("dMeasured Polarizationdt", None)
        self.idx_dvdt  = self.feat_index.get("dVdt", None)

        self.use_mp_identity_skip = use_mp_identity_skip
        self.mp_skip_feature_name = mp_skip_feature_name
        self.mp_skip_affine = mp_skip_affine  # (a,b) : skip = a*x + b (normalized)

        self._log_sigma = nn.Parameter(torch.zeros(len(self.targets)))  # for uncertainty

    def forward(self, x):
        x_cnn = x.permute(0, 2, 1)
        z = self.cnn(x_cnn)
        z = z.permute(0, 2, 1)
        h, _ = self.lstm(z)
        h = self.proj(h)
        h_last = h[:, -1, :]

        outs = []
        base_mp = None
        for t in self.targets:
            out_t = self.heads[t](h_last)
            if t == "Measured Polarization":
                base_mp = out_t
            outs.append(out_t)
        Y = torch.cat(outs, dim=-1)

        mp_i = self.targets.index("Measured Polarization")
        if base_mp is not None:
            if self.anchor_idxs:
                x_last = x[:, -1, :]
                anchor = x_last[:, self.anchor_idxs]
            else:
                anchor = torch.zeros((x.shape[0], 1), device=x.device)
            resid_in = torch.cat([h_last, anchor], dim=-1)
            delta = self.mp_residual(resid_in)

            if self.use_mp_identity_skip and (self.mp_skip_feature_name in self.feat_index):
                skip_feat_idx = self.feat_index[self.mp_skip_feature_name]
                skip_val = x[:, -1, skip_feat_idx:skip_feat_idx+1]  # normalized
                a, b = self.mp_skip_affine
                skip_affine = a*skip_val + b
                mp_out = skip_affine + delta
            else:
                mp_out = base_mp + delta

            Y = torch.cat([Y[:, :mp_i], mp_out, Y[:, mp_i+1:]], dim=-1)
        return Y

# ------------------------------
# 7) Training / Eval helpers (tuple/shape-safe)
# ------------------------------
def _unwrap_pred_target(out, yb):
    if isinstance(out, (list, tuple)): out = out[0]
    if isinstance(yb, (list, tuple)): yb = yb[0]
    if hasattr(out, "dim") and out.dim() == 3 and out.size(1) == 1: out = out.squeeze(1)
    if hasattr(yb,  "dim") and yb.dim()  == 3 and yb.size(1)  == 1: yb  = yb.squeeze(1)
    return out, yb

@torch.no_grad()
def _denorm(y: torch.Tensor, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    y = y.detach().cpu().numpy()
    return y * sigma + mu

class EMA:
    def __init__(self, model: nn.Module, decay=0.997):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k,v in model.state_dict().items() if v.dtype.is_floating_point}
    def update(self, model: nn.Module):
        with torch.no_grad():
            for k, v in model.state_dict().items():
                if k in self.shadow and v.dtype.is_floating_point:
                    self.shadow[k] = self.decay*self.shadow[k] + (1.0-self.decay)*v.detach()
    def load_shadow(self, model: nn.Module):
        with torch.no_grad():
            for k, v in model.state_dict().items():
                if k in self.shadow:
                    v.copy_(self.shadow[k])

def _mp_sample_weights_generic(model, xb: torch.Tensor, alpha=1.5, beta=1.5):
    idx_dmpdt = getattr(model, "idx_dmpdt", None)
    idx_dvdt  = getattr(model, "idx_dvdt", None)
    if idx_dmpdt is not None:
        s = xb[:, -1, idx_dmpdt]
    elif idx_dvdt is not None:
        s = xb[:, -1, idx_dvdt]
    else:
        return torch.ones(xb.size(0), device=xb.device)
    return 1.0 + alpha * torch.tanh(beta * torch.abs(s))

def train_generic_model(
    model: nn.Module, dl, val_dl,
    targets: List[str],
    epochs=120, lr=7e-4, patience=24,
    huber_delta=1.0, mp_weight=3.0,
    use_uncertainty=True,
    apply_change_point_weights=True
):
    if len(dl) == 0 or len(val_dl) == 0:
        raise RuntimeError("No training/validation windows. Reduce input_len or check cycle windows.")
    model = model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=30, T_mult=1, eta_min=2e-5)
    base_loss = nn.SmoothL1Loss(beta=huber_delta, reduction="none")
    clip_val = 1.0
    ema = EMA(model, decay=0.997)

    targ_index_map = {name:i for i,name in enumerate(targets)}
    mp_idx = targ_index_map.get("Measured Polarization", None)

    best, bad = float("inf"), 0; best_state=None

    for ep in range(1, epochs+1):
        model.train(); tr=0.0
        for xb, yb in dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            out = model(xb)
            out, yb = _unwrap_pred_target(out, yb)
            l_elem = base_loss(out, yb)
            if apply_change_point_weights and (mp_idx is not None):
                w_sample = _mp_sample_weights_generic(model, xb).unsqueeze(1)
                l_elem[:, mp_idx:mp_idx+1] = l_elem[:, mp_idx:mp_idx+1] * w_sample
            per_t = l_elem.mean(dim=0)
            if mp_idx is not None:
                w_t = torch.ones_like(per_t); w_t[mp_idx] = mp_weight
                per_t = per_t * w_t
            if use_uncertainty and hasattr(model, "_log_sigma"):
                s = model._log_sigma[:len(targets)]
                loss = torch.mean(torch.exp(-s)*per_t + s)
            else:
                loss = per_t.mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), clip_val)
            opt.step()
            ema.update(model)
            tr += loss.item()*xb.size(0)
        tr /= max(1,len(dl.dataset))

        model.eval(); vl=0.0
        snapshot = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        ema.load_shadow(model)
        with torch.no_grad():
            for xb, yb in val_dl:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                out = model(xb)
                out, yb = _unwrap_pred_target(out, yb)
                l_elem = base_loss(out, yb)
                if apply_change_point_weights and (mp_idx is not None):
                    w_sample = _mp_sample_weights_generic(model, xb).unsqueeze(1)
                    l_elem[:, mp_idx:mp_idx+1] = l_elem[:, mp_idx:mp_idx+1] * w_sample
                per_t = l_elem.mean(dim=0)
                if use_uncertainty and hasattr(model, "_log_sigma"):
                    s = model._log_sigma[:len(targets)]
                    vloss = torch.mean(torch.exp(-s)*per_t + s)
                else:
                    vloss = per_t.mean()
                vl += vloss.item()*xb.size(0)
        vl /= max(1,len(val_dl.dataset))
        model.load_state_dict(snapshot, strict=False)
        sched.step(ep)

        if vl < best-1e-9:
            best, bad = vl, 0
            best_state = {k:v.detach().cpu().clone() for k,v in ema.shadow.items()}
        else:
            bad += 1
        if bad>=patience: break

    if best_state is not None:
        with torch.no_grad():
            for k, v in model.state_dict().items():
                if k in best_state:
                    v.copy_(best_state[k])

    return model

@torch.no_grad()
def evaluate_model(model, dl, target_cols, targ_mu, targ_sigma) -> Dict[str,float]:
    if len(dl) == 0:
        return {}
    model.eval()
    yhats, ytrue = [], []
    for xb, yb in dl:
        xb = xb.to(DEVICE); yb = yb.to(DEVICE)
        out = model(xb)
        out, yb = _unwrap_pred_target(out, yb)
        yhats.append(out)
        ytrue.append(yb)
    YH = torch.cat(yhats, dim=0); YT = torch.cat(ytrue, dim=0)
    YH_dn = (YH.detach().cpu().numpy())*targ_sigma + targ_mu
    YT_dn = (YT.detach().cpu().numpy())*targ_sigma + targ_mu
    per_mae = np.mean(np.abs(YH_dn - YT_dn), axis=0)
    per_rmse = np.sqrt(np.mean((YH_dn - YT_dn)**2, axis=0)+1e-12)
    out={}
    for i,n in enumerate(target_cols):
        out[f"MAE/{n}"]=float(per_mae[i]); out[f"RMSE/{n}"]=float(per_rmse[i])
    out["MAE/mean"]=float(per_mae.mean()); out["RMSE/mean"]=float(per_rmse.mean())
    return out

# ------------------------------
# 8) Feature ranking + plots (TRAIN ONLY)
# ------------------------------
@torch.no_grad()
def rank_features(selector: TinyTFTSelector, dl: DataLoader, feat_names: List[str]):
    selector.eval(); acc=None; n=0
    for xb, _ in dl:
        xb = xb.to(DEVICE)
        out = selector(xb)         # (yhat, w)
        yhat, w = out if isinstance(out, (tuple, list)) else (out, None)
        if w is None: continue
        w = w.mean(dim=0).detach().cpu().numpy()
        acc = w if acc is None else (acc + w)
        n += 1
    if acc is None: return []
    weights = acc / max(1,n)
    order = np.argsort(-weights)
    return [(feat_names[i], float(weights[i])) for i in order]

def plot_top_features(ranking, top=20, fname="feature_importance_topXX.png"):
    use_pub_style()
    if not ranking: return
    names = [n for n,_ in ranking[:top]]
    scores= [s for _,s in ranking[:top]]
    fig = plt.figure(figsize=(10, max(4, 0.45*len(names)) )); ax = plt.gca()
    y = np.arange(len(names))[::-1]
    ax.barh(y, scores[::-1])
    ax.set_yticks(y); ax.set_yticklabels(names[::-1], fontsize=9)
    ax.set_xlabel("Importance (softmax weight)")
    ax.set_title(f"Top-{top} Feature Importance (TinyTFTSelector, train-only)")
    show_and_save(fig, fname)

# ------------------------------
# 9) Combined prediction figure (clean labels)
# ------------------------------
@torch.no_grad()
def build_val_times(val_raw_segments, wc: WindowConf, time_col: str = "Time") -> np.ndarray:
    xs = []
    for seg in val_raw_segments:
        if time_col not in seg.columns: continue
        t = seg[time_col].values
        L = len(t) - wc.input_len - wc.pred_len + 1
        if L <= 0: continue
        xs.extend(t[wc.input_len : wc.input_len + L])
    return np.asarray(xs, dtype=float)

def _resample_uniform_time(x: np.ndarray, Y: np.ndarray, step: float) -> Tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=float); Y = np.asarray(Y, dtype=float)
    if x.ndim != 1: x = x.reshape(-1)
    if len(x) < 2:  return x, Y
    xu, idx = np.unique(x, return_index=True); Yu = Y[idx]
    if len(xu) < 2 or step <= 0: return xu, Yu
    xg = np.arange(xu[0], xu[-1] + 0.5 * step, step, dtype=float)
    if Yu.ndim == 1:
        Yg = np.interp(xg, xu, Yu)
    else:
        cols = [np.interp(xg, xu, Yu[:, j]) for j in range(Yu.shape[1])]
        Yg = np.stack(cols, axis=1)
    return xg, Yg

@torch.no_grad()
def plot_predictions_train_test_like_splits(
    model, dl_val, targets, targ_mu, targ_sigma,
    train_cycles_raw: List[pd.DataFrame],
    test_cycles_raw:  List[pd.DataFrame],
    tag="cnnbilstm",
    val_times=None, max_points_per_cycle: int = 2000,
    c1_end=2.515, c2_end=7.505
):
    if len(dl_val) == 0: return
    use_pub_style()

    model.eval()
    yhats, ytrue = [], []
    for xb, yb in dl_val:
        xb = xb.to(DEVICE); yb = yb.to(DEVICE)
        out = model(xb)
        out, yb = _unwrap_pred_target(out, yb)
        yhats.append(out); ytrue.append(yb)
    YH = torch.cat(yhats, dim=0); YT = torch.cat(ytrue, dim=0)
    YH_dn = _denorm(YH, targ_mu, targ_sigma)

    if val_times is None or len(val_times) != len(YH_dn):
        val_times = np.arange(len(YH_dn), dtype=float)

    eps = 1e-9
    masks = [
        ("C1", (val_times <= c1_end + eps), "-"),
        ("C2", (val_times >  c1_end + eps) & (val_times <= c2_end + eps), "--"),
        ("C3", (val_times >  c2_end + eps), "-."),
    ]

    R = len(targets)
    fig, axs = plt.subplots(R, 1, figsize=(14, 2.7*R), sharex=False)
    if R == 1: axs = [axs]
    styles = [("C1","-"), ("C2","--"), ("C3","-.")]

    for i, name in enumerate(targets):
        ax = axs[i]
        # Ground truth lines (both train and test segments) but labeled simply "Ground Truth Ck"
        for (cyc_label, ls), seg in zip(styles, train_cycles_raw):
            if seg is None or seg.empty: continue
            ax.plot(seg["Time"].values, seg[name].values, ls, label=f"Ground Truth {cyc_label}", alpha=0.70)
        for (cyc_label, ls), seg in zip(styles, test_cycles_raw):
            if seg is None or seg.empty: continue
            ax.plot(seg["Time"].values, seg[name].values, ls, linewidth=2.0, alpha=0.90)

        # Predictions overlay (test regions by mask)
        ti = i
        plotted_labels=set()
        for cyc_name, m, ls in masks:
            if not m.any(): continue
            x_c   = val_times[m]
            YH_c  = YH_dn[m, ti:ti+1]
            step = float(np.median(np.diff(x_c))) if len(x_c) >= 3 else 1.0
            step = max(step, 1e-9)
            xg, YHg = _resample_uniform_time(x_c, YH_c, step)
            if len(xg) > max_points_per_cycle:
                stride = int(np.ceil(len(xg) / max_points_per_cycle))
                xg = xg[::stride]; YHg = YHg[::stride]
            lab = f"Prediction {cyc_name}"
            if lab in plotted_labels:
                ax.plot(xg, YHg[:, 0], ls, linewidth=1.6, alpha=0.95)
            else:
                ax.plot(xg, YHg[:, 0], ls, linewidth=1.6, alpha=0.95, label=lab)
                plotted_labels.add(lab)

        for vline in (2.515, 7.505):
            ax.axvline(vline, linestyle=":", linewidth=0.8, alpha=0.5)

        ax.set_ylabel(name)
        ax.set_title(f"Predictions vs Ground Truth — {name}")
    axs[-1].set_xlabel("Time (ms)")
    axs[-1].legend(ncol=3, fontsize=9)
    plt.tight_layout()
    show_and_save(fig, f"{tag}_PREDICTIONS_vs_GT.png")

# ------------------------------
# 10) Quality audit + MP error CDF util
# ------------------------------
def quality_audit_and_plots(model, dl_val, targets, targ_mu, targ_std, model_name="CNNBiLSTM"):
    if len(dl_val) == 0: return {}
    YH_all, YT_all = [], []
    for xb, yb in dl_val:
        xb = xb.to(DEVICE); yb = yb.to(DEVICE)
        with torch.no_grad():
            out = model(xb)
        out, yb = _unwrap_pred_target(out, yb)
        YH_all.append(out.cpu().numpy())
        YT_all.append(yb.cpu().numpy())
    YH = np.vstack(YH_all); YT = np.vstack(YT_all)
    YH_dn = YH * targ_std.values + targ_mu.values
    YT_dn = YT * targ_std.values + targ_mu.values

    # Persistence baseline: y_{t+1} = y_t
    YP_dn = np.roll(YT_dn, 1, axis=0); YP_dn[0,:] = YT_dn[0,:]

    per_mae_model = np.mean(np.abs(YH_dn-YT_dn), axis=0)
    per_rmse_model= np.sqrt(np.mean((YH_dn-YT_dn)**2, axis=0)+1e-12)
    per_mae_base  = np.mean(np.abs(YP_dn-YT_dn), axis=0)
    per_rmse_base = np.sqrt(np.mean((YP_dn-YT_dn)**2, axis=0)+1e-12)

    per_range = YT_dn.max(axis=0) - YT_dn.min(axis=0)
    per_std   = YT_dn.std(axis=0) + 1e-12

    nmae_model = per_mae_model / (per_range + 1e-12)
    nmae_base  = per_mae_base  / (per_range + 1e-12)
    nrmse_model= per_rmse_model/ per_std
    nrmse_base = per_rmse_base / per_std

    rows=[]
    for i,t in enumerate(targets):
        rows.append({
            "target": t,
            "MAE_model": per_mae_model[i], "RMSE_model": per_rmse_model[i],
            "MAE_base": per_mae_base[i],   "RMSE_base": per_rmse_base[i],
            "NMAE_model": nmae_model[i],   "NMAE_base": nmae_base[i],
            "NRMSE_model": nrmse_model[i], "NRMSE_base": nrmse_base[i],
            "range_true": per_range[i],    "std_true": per_std[i]
        })
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS_DIR, f"quality_audit_{safe_name(model_name)}.csv"), index=False)
    print("[QUALITY AUDIT] saved CSV + plots.")

    use_pub_style()
    # Absolute MAE bars (x labels not tilted)
    fig = plt.figure(figsize=(10,5)); ax=plt.gca()
    x = np.arange(len(targets)); w = 0.35
    ax.bar(x - w/2, per_mae_model, width=w, label=f"{model_name} MAE")
    ax.bar(x + w/2, per_mae_base,  width=w, label="Persistence MAE", alpha=0.7)
    ax.set_xticks(x); ax.set_xticklabels(targets, rotation=0)  # <- straight text
    ax.set_title("Model vs Persistence — Absolute MAE")
    ax.set_ylabel("MAE"); ax.legend()
    show_and_save(fig, f"qa_abs_mae_{safe_name(model_name)}.png")

    # Normalized MAE bars (x labels not tilted)
    fig = plt.figure(figsize=(10,5)); ax=plt.gca()
    ax.bar(x - w/2, nmae_model, width=w, label=f"{model_name} NMAE(range)")
    ax.bar(x + w/2, nmae_base,  width=w, label="Persistence NMAE(range)", alpha=0.7)
    ax.set_xticks(x); ax.set_xticklabels(targets, rotation=0)  # <- straight text
    ax.set_title("Normalized MAE by range — lower is better")
    ax.set_ylabel("NMAE"); ax.legend()
    show_and_save(fig, f"qa_norm_mae_{safe_name(model_name)}.png")

    # MP error CDF
    mp_i = targets.index("Measured Polarization")
    e = np.abs(YH_dn[:, mp_i]-YT_dn[:, mp_i])
    fig = plt.figure(figsize=(8,4)); ax=plt.gca()
    xs = np.sort(e); ys = np.linspace(0,1,len(xs))
    ax.plot(xs, ys, label=f"{model_name}")
    ax.set_xlabel("|Error| (MP)"); ax.set_ylabel("CDF"); ax.set_title("MP |error| CDF")
    ax.legend()
    show_and_save(fig, f"mp_error_cdf_{safe_name(model_name)}.png")
    return df

def collect_mp_abs_errors(model, dl, targ_mu, targ_std, targets):
    if dl is None or len(dl) == 0: return None
    mu_np = targ_mu.values.astype(np.float32) if isinstance(targ_mu, pd.Series) else np.asarray(targ_mu, dtype=np.float32)
    sd_np = targ_std.values.astype(np.float32) if isinstance(targ_std, pd.Series) else np.asarray(targ_std, dtype=np.float32)
    arr=[]
    with torch.no_grad():
        for xb, yb in dl:
            xb = xb.to(DEVICE); yb = yb.to(DEVICE)
            out = model(xb)
            out, yb = _unwrap_pred_target(out, yb)
            yhd = (out.cpu().numpy())*sd_np + mu_np
            ytd = (yb.cpu().numpy())*sd_np + mu_np
            mp_i = targets.index("Measured Polarization")
            arr.append(np.abs(yhd[:, mp_i]-ytd[:, mp_i]))
    return np.concatenate(arr, axis=0) if arr else None

def plot_multi_baseline_mp_cdf(error_dict: Dict[str, np.ndarray], fname="mp_error_cdf_multi.png"):
    use_pub_style()
    fig = plt.figure(figsize=(9,5)); ax = plt.gca()
    for name, e in error_dict.items():
        if e is None or len(e)==0: continue
        xs = np.sort(e); ys = np.linspace(0,1,len(xs))
        ax.plot(xs, ys, label=name)
    ax.set_xlabel("|Error| (MP)"); ax.set_ylabel("CDF")
    ax.set_title("MP |error| CDF — model vs baselines")
    ax.legend()
    show_and_save(fig, fname)

# ------------------------------
# 11) Simple LSTM & GRU (for DM tests)
# ------------------------------
class RNNBaseline(nn.Module):
    def __init__(self, d_in, hidden=96, rnn="lstm", targets=(), p=0.1):
        super().__init__()
        self.targets = list(targets)
        if rnn.lower()=="gru":
            self.rnn = nn.GRU(input_size=d_in, hidden_size=hidden, num_layers=1, batch_first=True)
        else:
            self.rnn = nn.LSTM(input_size=d_in, hidden_size=hidden, num_layers=1, batch_first=True)
        self.heads = nn.ModuleDict({t: nn.Sequential(
            nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(p),
            nn.Linear(hidden, 1)
        ) for t in self.targets})
        self._log_sigma = nn.Parameter(torch.zeros(len(self.targets)))
        self.idx_dmpdt = None; self.idx_dvdt = None
    def forward(self, x):
        h,_ = self.rnn(x)
        h_last = h[:, -1, :]
        outs = [self.heads[t](h_last) for t in self.targets]
        return torch.cat(outs, dim=-1)

# ------------------------------
# 12) Transformer & TCN baselines
# ------------------------------
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=4096, dropout=0.0):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0)/d_model))
        pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))
        self.drop = nn.Dropout(dropout)
    def forward(self, x):
        L = x.size(1)
        return self.drop(x + self.pe[:, :L, :])

class TransformerBaseline(nn.Module):
    def __init__(self, d_in, d_model=128, nhead=4, num_layers=2, dim_ff=256, targets=(), p_drop=0.1):
        super().__init__()
        self.targets = list(targets)
        self.inp = nn.Linear(d_in, d_model)
        self.pos = PositionalEncoding(d_model, dropout=p_drop)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            batch_first=True, dropout=p_drop, activation="gelu"
        )
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.proj = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(p_drop))
        self.heads = nn.ModuleDict({t: nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(p_drop),
            nn.Linear(d_model, 1)
        ) for t in self.targets})
        self._log_sigma = nn.Parameter(torch.zeros(len(self.targets)))
        self.idx_dmpdt = None; self.idx_dvdt = None
    def forward(self, x):
        z = self.inp(x); z = self.pos(z); h = self.enc(z)
        h_last = self.proj(h[:, -1, :])
        outs = [self.heads[t](h_last) for t in self.targets]
        return torch.cat(outs, dim=-1)

class TCNBlock(nn.Module):
    def __init__(self, d_in, d_out, k=3, dil=1, p=0.1):
        super().__init__()
        pad = (k-1)*dil
        self.net = nn.Sequential(
            nn.Conv1d(d_in, d_out, kernel_size=k, padding=pad, dilation=dil),
            nn.GELU(), nn.Dropout(p),
            nn.Conv1d(d_out, d_out, kernel_size=k, padding=pad, dilation=dil),
            nn.GELU(), nn.Dropout(p),
        )
        self.proj = nn.Conv1d(d_in, d_out, kernel_size=1) if d_in!=d_out else nn.Identity()
        self.norm = nn.BatchNorm1d(d_out)
    def forward(self, x):
        y = self.net(x); y = y[..., :x.size(-1)]
        return self.norm(y + self.proj(x))

class TCNBaseline(nn.Module):
    def __init__(self, d_in, channels=(64,64,64,64), targets=(), p=0.1):
        super().__init__()
        self.targets = list(targets)
        blocks = []; c_prev = d_in; dils = [1,2,4,8]
        for c, dil in zip(channels, dils[:len(channels)]):
            blocks.append(TCNBlock(c_prev, c, k=3, dil=dil, p=p)); c_prev = c
        self.tcn = nn.Sequential(*blocks)
        self.proj = nn.Sequential(nn.Linear(c_prev, c_prev), nn.GELU(), nn.Dropout(p))
        self.heads = nn.ModuleDict({t: nn.Sequential(
            nn.Linear(c_prev, c_prev), nn.GELU(), nn.Dropout(p),
            nn.Linear(c_prev, 1)
        ) for t in self.targets})
        self._log_sigma = nn.Parameter(torch.zeros(len(self.targets)))
        self.idx_dmpdt = None; self.idx_dvdt = None
    def forward(self, x):
        z = x.permute(0,2,1)
        y = self.tcn(z)
        h_last = self.proj(y[:, :, -1])
        outs = [self.heads[t](h_last) for t in self.targets]
        return torch.cat(outs, dim=-1)

# ------------------------------
# 13) LightGBM / HistGBR baseline (tabular)
# ------------------------------
def build_tabular_from_segments(segments, feat_cols, targets, wc):
    Xs, Ys = [], []
    for seg in segments:
        X = seg[feat_cols].values.astype(np.float32)
        Y = seg[targets].values.astype(np.float32)
        n = len(X) - wc.input_len - wc.pred_len + 1
        if n <= 0: continue
        for i in range(n):
            Xs.append(X[i:i+wc.input_len].reshape(-1))
            Ys.append(Y[i+wc.input_len])
    if not Xs:
        return np.zeros((0, len(feat_cols)*wc.input_len), dtype=np.float32), np.zeros((0, len(targets)), dtype=np.float32)
    return np.stack(Xs, axis=0), np.stack(Ys, axis=0)

def train_lgbm_baseline(tr_segments, te_segments, feat_cols, targets, wc):
    try:
        import lightgbm as lgb
        USE_LGBM = True
    except Exception:
        from sklearn.experimental import enable_hist_gradient_boosting  # noqa
        from sklearn.ensemble import HistGradientBoostingRegressor
        from sklearn.multioutput import MultiOutputRegressor
        USE_LGBM = False
    Xtr, Ytr = build_tabular_from_segments(tr_segments, feat_cols, targets, wc)
    Xte, Yte = build_tabular_from_segments(te_segments, feat_cols, targets, wc)
    if Xtr.shape[0] == 0 or Xte.shape[0] == 0:
        return None, None, None
    if USE_LGBM:
        models = []
        for j in range(Ytr.shape[1]):
            m = lgb.LGBMRegressor(
                n_estimators=600, learning_rate=0.05, subsample=0.8,
                colsample_bytree=0.8, max_depth=-1, num_leaves=64, reg_alpha=0.0, reg_lambda=1.0
            )
            m.fit(Xtr, Ytr[:, j]); models.append(m)
        def _predict(X):
            cols = [models[j].predict(X) for j in range(len(models))]
            return np.stack(cols, axis=1)
        return _predict, Xte, Yte
    else:
        from sklearn.ensemble import HistGradientBoostingRegressor
        from sklearn.multioutput import MultiOutputRegressor
        base = HistGradientBoostingRegressor(max_depth=6, max_iter=700, learning_rate=0.05)
        m = MultiOutputRegressor(base).fit(Xtr, Ytr)
        def _predict(X): return m.predict(X)
        return _predict, Xte, Yte

def evaluate_tabular_predictor(predict_fn, Xte, Yte, targ_mu, targ_sigma, targets):
    YH = predict_fn(Xte)
    YH_dn = YH * targ_sigma + targ_mu
    YT_dn = Yte * targ_sigma + targ_mu
    per_mae = np.mean(np.abs(YH_dn - YT_dn), axis=0)
    per_rmse = np.sqrt(np.mean((YH_dn - YT_dn)**2, axis=0)+1e-12)
    out = {}
    for i,n in enumerate(targets):
        out[f"MAE/{n}"]  = float(per_mae[i])
        out[f"RMSE/{n}"] = float(per_rmse[i])
    out["MAE/mean"]  = float(per_mae.mean())
    out["RMSE/mean"] = float(per_rmse.mean())
    return out, YT_dn, YH_dn

# ------------------------------
# 14) DM test + CV utilities
# ------------------------------
def dm_test(errors_model: np.ndarray, errors_base: np.ndarray, h: int = 1, power: int = 2):
    n = min(len(errors_model), len(errors_base))
    e1 = np.asarray(errors_model[:n]); e2 = np.asarray(errors_base[:n])
    l1 = np.abs(e1) if power == 1 else e1**2
    l2 = np.abs(e2) if power == 1 else e2**2
    d = l1 - l2
    T = len(d)
    if T < 3: return np.nan, np.nan
    dbar = np.mean(d)
    lag = max(0, h-1)
    gamma0 = np.var(d, ddof=1); S = gamma0
    for j in range(1, lag+1):
        cov = np.cov(d[:-j], d[j:], ddof=1)[0,1]; w = 1 - j/(lag+1)
        S += 2*w*cov
    var_dbar = S / T
    if var_dbar <= 0: return np.nan, np.nan
    dm_stat = dbar / np.sqrt(var_dbar)
    def _norm_cdf(x): return 0.5*(1+erf(x/np.sqrt(2)))
    pval = 2*(1 - _norm_cdf(abs(dm_stat)))
    return float(dm_stat), float(pval)

def rolling_origin_cv_and_dm(main_model, tr_segments, va_segments, feat_cols, targets, wc, targ_mu, targ_std):
    ds_tr = ConcatDataset([SeqDataset(seg, feat_cols, targets, wc)
                           for seg in tr_segments if len(seg) >= wc.input_len+wc.pred_len])
    ds_va = ConcatDataset([SeqDataset(seg, feat_cols, targets, wc)
                           for seg in va_segments if len(seg) >= wc.input_len+wc.pred_len])
    if len(ds_tr)==0 or len(ds_va)==0:
        print("[CV] No windows for CV.")
        return
    dl_tr = DataLoader(ds_tr, batch_size=64, shuffle=True)
    dl_va = DataLoader(ds_va, batch_size=64, shuffle=False)

    lstm = RNNBaseline(d_in=len(feat_cols), hidden=96, rnn="lstm", targets=targets).to(DEVICE)
    lstm = train_generic_model(lstm, dl_tr, dl_va, targets, epochs=40, lr=8e-4, patience=10, use_uncertainty=True)
    gru  = RNNBaseline(d_in=len(feat_cols), hidden=96, rnn="gru",  targets=targets).to(DEVICE)
    gru  = train_generic_model(gru,  dl_tr, dl_va, targets, epochs=40, lr=8e-4, patience=10, use_uncertainty=True)

    mu_np = targ_mu.values.astype(np.float32); sd_np = targ_std.values.astype(np.float32)
    def _collect_abs_err(model):
        model.eval(); arr=[]
        with torch.no_grad():
            for xb, yb in dl_va:
                xb = xb.to(DEVICE); yb = yb.to(DEVICE)
                out = model(xb)
                out, yb = _unwrap_pred_target(out, yb)
                yhd = (out.cpu().numpy())*sd_np + mu_np
                ytd = (yb.cpu().numpy())*sd_np + mu_np
                mp_i = targets.index("Measured Polarization")
                arr.append(np.abs(yhd[:, mp_i]-ytd[:, mp_i]))
        return np.concatenate(arr, axis=0)

    e_model = _collect_abs_err(main_model)
    e_lstm  = _collect_abs_err(lstm)
    e_gru   = _collect_abs_err(gru)

    # Persistence from ground truth
    YT_all=[]
    with torch.no_grad():
        for xb, yb in dl_va:
            yb = yb.to(DEVICE)
            yb = _unwrap_pred_target(yb, yb)[1]
            YT_all.append(yb.cpu().numpy())
    YT = np.vstack(YT_all)
    YT_dn = YT * sd_np + mu_np
    mp_i = targets.index("Measured Polarization")
    y_true = YT_dn[:, mp_i]
    y_pers = np.roll(y_true, 1); y_pers[0] = y_true[0]
    e_pers = np.abs(y_pers - y_true)

    for name, base_err in [("Persistence", e_pers), ("LSTM", e_lstm), ("GRU", e_gru)]:
        stat, p = dm_test(e_model, base_err, h=1, power=2)
        print(f"[DM] CNNBiLSTM vs {name}: stat={stat:.3f} p={p:.3g}")

# ------------------------------
# 15) Robustness + Diagram
# ------------------------------
def apply_noise_downsample(df, noise_frac=0.0, ds_factor=1, cols_noise=None):
    d = df.copy()
    if ds_factor > 1:
        d = d.iloc[::ds_factor, :].reset_index(drop=True)
    if noise_frac > 0.0:
        if cols_noise is None:
            cols_noise = [c for c in d.columns if c not in ["Time"]]
        rng = np.random.default_rng(1234)
        for c in cols_noise:
            sd = float(np.nanstd(d[c].values))
            if sd == 0 or np.isnan(sd): continue
            d[c] = d[c] + rng.normal(0.0, noise_frac*sd, size=len(d))
    return d

def robustness_suite(c1, c2, c3, targets, time_col, v_col, base_features,
                     topk, wc, noise_fracs=(0.0, 0.25, 0.5), ds_factors=(1,2,4), epochs=60):
    results = []
    for nf in noise_fracs:
        for ds in ds_factors:
            c1p = add_target_rolling(add_target_lags(make_voltage_features(apply_noise_downsample(c1, nf, ds), time_col=time_col, v_col=v_col), targets, K=8), targets)
            c2p = add_target_rolling(add_target_lags(make_voltage_features(apply_noise_downsample(c2, nf, ds), time_col=time_col, v_col=v_col), targets, K=8), targets)
            c3p = add_target_rolling(add_target_lags(make_voltage_features(apply_noise_downsample(c3, nf, ds), time_col=time_col, v_col=v_col), targets, K=8), targets)
            c1_tr, c1_te = split_80_20(c1p); c2_tr, c2_te = split_80_20(c2p); c3_tr, c3_te = split_80_20(c3p)
            df_train = pd.concat([c1_tr, c2_tr, c3_tr], axis=0).reset_index(drop=True)
            df_val   = pd.concat([c1_te, c2_te, c3_te], axis=0).reset_index(drop=True)

            feat_mu  = df_train[base_features].mean()
            feat_std = df_train[base_features].std().replace(0, 1)
            targ_mu  = df_train[targets].mean()
            targ_std = df_train[targets].std().replace(0, 1)

            def rebuild(d):
                X = (d[topk] - feat_mu[topk]) / feat_std[topk]
                Y = (d[targets] - targ_mu) / targ_std
                return pd.concat([X, Y], axis=1)

            tr_segments = [rebuild(c) for c in [c1_tr, c2_tr, c3_tr]]
            va_segments = [rebuild(c) for c in [c1_te, c2_te, c3_te]]

            ds_tr = ConcatDataset([SeqDataset(seg, topk, targets, wc) for seg in tr_segments if len(seg) >= wc.input_len+wc.pred_len])
            ds_va = ConcatDataset([SeqDataset(seg, topk, targets, wc) for seg in va_segments if len(seg) >= wc.input_len+wc.pred_len])
            if len(ds_tr)==0 or len(ds_va)==0:
                continue
            dl_tr = DataLoader(ds_tr, batch_size=64, shuffle=True)
            dl_va = DataLoader(ds_va, batch_size=64, shuffle=False)

            MP="Measured Polarization"; MP_LAG1="Measured Polarization_lag1"
            a = float(feat_std.get(MP_LAG1, 1.0) / targ_std[MP])
            b = float((feat_mu.get(MP_LAG1, 0.0) - targ_mu[MP]) / targ_std[MP])

            mdl = CNNBiLSTM(d_in=len(topk), d_cnn=64, cnn_layers=3, d_hidden=96, targets=targets,
                            rnn_layers=2, rnn_dropout=0.10, head_dropout=0.20, feature_names=topk,
                            mp_resid_anchors=[n for n in ["Measured Polarization_lag1","Measured Polarization_lag2","dMeasured Polarizationdt","Drive Voltage","dVdt"] if n in topk],
                            use_mp_identity_skip=True, mp_skip_feature_name=MP_LAG1, mp_skip_affine=(a, b))
            mdl = train_generic_model(mdl, dl_tr, dl_va, targets, epochs=epochs, lr=7e-4, patience=14,
                                      huber_delta=1.0, mp_weight=3.5, use_uncertainty=True)
            mu_np = targ_mu.values.astype(np.float32); sd_np = targ_std.values.astype(np.float32)
            m = evaluate_model(mdl, dl_va, targets, mu_np, sd_np)
            results.append({"noise_frac": nf, "downsample": ds, **m})

    df = pd.DataFrame(results)
    df.to_csv(os.path.join(RESULTS_DIR, "robustness_metrics.csv"), index=False)

    if not df.empty:
        use_pub_style()
        piv = df.pivot(index="downsample", columns="noise_frac", values="MAE/Measured Polarization")
        fig = plt.figure(figsize=(6,4)); ax = plt.gca()
        im = ax.imshow(piv.values, aspect="auto")
        ax.set_yticks(range(len(piv.index))); ax.set_yticklabels(piv.index)
        ax.set_xticks(range(len(piv.columns))); ax.set_xticklabels([f"{c:.2f}" for c in piv.columns])
        ax.set_xlabel("Noise fraction (×σ)"); ax.set_ylabel("Downsample factor")
        ax.set_title("Robustness: MP MAE vs noise & downsample")
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                ax.text(j, i, f"{piv.values[i,j]:.3g}", ha="center", va="center", color="w", fontsize=9)
        fig.colorbar(im, ax=ax, label="MP MAE")
        show_and_save(fig, "robustness_mp_mae_heatmap.png")
    return df

def draw_method_diagram_identity_skip(fname="method_identity_skip.png"):
    use_pub_style()
    fig, ax = plt.subplots(figsize=(11,4))
    ax.set_axis_off()

    def box(xy, w, h, text, fc="#F5F7FB"):
        # Rounded box with visible text inside
        patch = FancyBboxPatch((xy[0], xy[1]), w, h,
                               boxstyle="round,pad=0.02,rounding_size=0.04",
                               linewidth=1.5, edgecolor="#8EA0B6", facecolor=fc, zorder=2)
        ax.add_patch(patch)
        ax.text(xy[0]+w/2, xy[1]+h/2, text, ha="center", va="center",
                fontsize=11, color="#1B2430", zorder=3)

    def arrow(xy1, xy2, text=None):
        ax.annotate("", xy=xy2, xytext=xy1,
                    arrowprops=dict(arrowstyle="->", lw=1.6, color="#4C596B"), zorder=4)
        if text:
            ax.text((xy1[0]+xy2[0])/2, (xy1[1]+xy2[1])/2 + 0.05, text,
                    ha="center", va="bottom", fontsize=10, color="#4C596B", zorder=4)

    # Layout coordinates
    box_h = 0.28
    box_w = 1.25
    y_main = 0.55
    y_skip = 0.12

    box((0.20, y_main), box_w, box_h, "Input window\n(L × F)")
    box((1.55, y_main), box_w, box_h, "Multi-scale CNN")
    box((2.90, y_main), box_w, box_h, "BiLSTM")
    box((4.25, y_main), box_w, box_h, "Projection hₜ")
    box((4.25, y_skip), box_w, box_h, "MP_lag1 (norm)\nidentity skip")
    box((5.60, y_main), 1.50, box_h, "Residual head Δ")
    box((7.35, y_main), box_w, box_h, "ŷ_MP = skip + Δ")
    box((5.00, 0.95),  1.60, box_h, "Heads (other targets)")

    arrow((0.20+box_w, y_main+box_h/2), (1.55, y_main+box_h/2))
    arrow((1.55+box_w, y_main+box_h/2), (2.90, y_main+box_h/2))
    arrow((2.90+box_w, y_main+box_h/2), (4.25, y_main+box_h/2))
    arrow((4.25+box_w/2, y_skip+box_h), (4.25+box_w/2, y_main), "affine (a·x+b)")
    arrow((4.25+box_w, y_main+box_h/2), (5.60, y_main+box_h/2))
    arrow((5.60+1.50, y_main+box_h/2), (7.35, y_main+box_h/2))
    arrow((4.25+box_w/2, y_main+box_h), (5.00, 0.95+box_h))

    ax.set_xlim(0.0, 9.0); ax.set_ylim(0.0, 1.5)
    show_and_save(fig, fname)

# ------------------------------
# 16) Main
# ------------------------------
def main():
    warnings.filterwarnings("ignore", category=FutureWarning)
    print(f"Using device: {DEVICE}")

    df = load_and_prepare(DATA_PATH)
    if len(df) < 3:
        raise RuntimeError("Dataset too small.")
    dt_med = np.median(np.diff(df['Time'].values))
    print(f"[SANITY] Median time step (ms): {dt_med}")

    plot_cycle_splits(df)

    targets  = ["Capacitance","Dielectric Constant","Instantaneous Current","Measured Polarization"]
    time_col = "Time"; v_col = "Drive Voltage"

    c1, c2, c3 = get_cycles(df)
    c1f = add_target_rolling(add_target_lags(make_voltage_features(c1, time_col=time_col, v_col=v_col), targets, K=8), targets)
    c2f = add_target_rolling(add_target_lags(make_voltage_features(c2, time_col=time_col, v_col=v_col), targets, K=8), targets)
    c3f = add_target_rolling(add_target_lags(make_voltage_features(c3, time_col=time_col, v_col=v_col), targets, K=8), targets)

    c1_tr, c1_te = split_80_20(c1f); c2_tr, c2_te = split_80_20(c2f); c3_tr, c3_te = split_80_20(c3f)
    df_train = pd.concat([c1_tr, c2_tr, c3_tr], axis=0).reset_index(drop=True)
    df_val   = pd.concat([c1_te, c2_te, c3_te], axis=0).reset_index(drop=True)

    exclude = set(targets + [time_col])
    base_features = [c for c in df_train.columns if c not in exclude]

    feat_mu  = df_train[base_features].mean()
    feat_std = df_train[base_features].std().replace(0, 1)
    targ_mu  = df_train[targets].mean()
    targ_std = df_train[targets].std().replace(0, 1)

    def norm_df_full(d: pd.DataFrame) -> pd.DataFrame:
        X = (d[base_features] - feat_mu) / feat_std
        Y = (d[targets] - targ_mu) / targ_std
        return pd.concat([X, Y], axis=1)

    wc = WindowConf(input_len=24, pred_len=1)
    train_segments = [norm_df_full(c) for c in [c1_tr, c2_tr, c3_tr]]
    val_segments   = [norm_df_full(c) for c in [c1_te, c2_te, c3_te]]

    # === Train-only selector (no leakage) ===
    ds_sel_tr = ConcatDataset([SeqDataset(seg, base_features, targets, wc)
                               for seg in train_segments if len(seg) >= wc.input_len+wc.pred_len])
    dl_sel_tr = DataLoader(ds_sel_tr, batch_size=64, shuffle=True)
    dl_sel_tr_eval = DataLoader(ds_sel_tr, batch_size=64, shuffle=False)

    selector = TinyTFTSelector(num_features=len(base_features), d_model=48, d_hidden=96, num_targets=len(targets)).to(DEVICE)
    selector = train_generic_model(selector, dl_sel_tr, dl_sel_tr_eval, targets, epochs=60, lr=1e-3, patience=12,
                                   huber_delta=1.0, mp_weight=1.0, use_uncertainty=False, apply_change_point_weights=False)
    ranking = rank_features(selector, dl_sel_tr_eval, base_features)  # TRAIN ONLY
    pd.DataFrame(ranking, columns=["feature","score"]).to_csv(os.path.join(RESULTS_DIR, "feature_ranking.csv"), index=False)
    print("Top 16 features:")
    for i,(n,s) in enumerate(ranking[:16],1):
        print(f"{i:2d}. {n:>28s}  {s:.4f}")
    plot_top_features(ranking, top=min(20, len(ranking)), fname="feature_importance_topXX.png")

    K = min(16, len(ranking))
    topk = [name for name,_ in ranking[:K]]
    must_have = [
        "Measured Polarization_lag1", "Measured Polarization_lag2",
        "dMeasured Polarizationdt", "Drive Voltage", "dVdt"
    ]
    for m in must_have:
        if m in base_features and m not in topk:
            topk.append(m)
    print(f"\nUsing Top-{len(topk)} features (with forced anchors):\n  {topk}")

    def rebuild_for_topk(d: pd.DataFrame) -> pd.DataFrame:
        X = (d[topk] - feat_mu[topk]) / feat_std[topk]
        Y = (d[targets] - targ_mu) / targ_std
        return pd.concat([X, Y], axis=1)

    tr_top_segments = [rebuild_for_topk(c) for c in [c1_tr, c2_tr, c3_tr]]
    va_top_segments = [rebuild_for_topk(c) for c in [c1_te, c2_te, c3_te]]

    # Oversampling (change points)
    def compute_segment_window_weights(seg: pd.DataFrame, wc: WindowConf,
                                       signal_cols=("dVdt","dMeasured Polarizationdt","dMeasured Polarization"),
                                       fallback_cols=("Measured Polarization","Drive Voltage")) -> List[float]:
        L = len(seg) - wc.input_len - wc.pred_len + 1
        if L <= 0: return []
        sig = None
        for col in signal_cols:
            if col in seg.columns:
                sig = seg[col].values.astype(float); break
        if sig is None:
            for col in fallback_cols:
                if col in seg.columns:
                    arr = seg[col].values.astype(float)
                    sig = np.gradient(arr); break
        if sig is None: sig = np.zeros(len(seg), dtype=float)
        wts = []
        denom = np.nanpercentile(np.abs(sig), 95) + 1e-9
        for i in range(L):
            j = i + wc.input_len
            lo = max(0, j-3); hi = min(len(sig), j+1)
            local = np.mean(np.abs(sig[lo:hi])) if hi > lo else 0.0
            w = 1.0 + 7.0 * float(local / denom)
            wts.append(w)
        return wts

    def build_weights_for_concat(segments: List[pd.DataFrame], wc: WindowConf) -> np.ndarray:
        all_w = []
        for seg in segments:
            all_w.extend( compute_segment_window_weights(seg, wc) )
        if not all_w:
            return np.array([1.0], dtype=np.float32)
        return np.array(all_w, dtype=np.float32)

    ds_tr_top = ConcatDataset([SeqDataset(seg, topk, targets, wc)
                               for seg in tr_top_segments if len(seg) >= wc.input_len+wc.pred_len])
    ds_va_top = ConcatDataset([SeqDataset(seg, topk, targets, wc)
                               for seg in va_top_segments if len(seg) >= wc.input_len+wc.pred_len])

    train_weights = build_weights_for_concat([c1_tr, c2_tr, c3_tr], wc)
    if len(train_weights) != len(ds_tr_top):
        train_weights = build_weights_for_concat(tr_top_segments, wc)
        if len(train_weights) != len(ds_tr_top):
            train_weights = np.ones(len(ds_tr_top), dtype=np.float32)

    sampler = WeightedRandomSampler(torch.as_tensor(train_weights, dtype=torch.double),
                                    num_samples=len(train_weights), replacement=True)

    dl_tr = DataLoader(ds_tr_top, batch_size=64, sampler=sampler)
    dl_va = DataLoader(ds_va_top, batch_size=64, shuffle=False)

    val_raw_segments_all = [c1_te, c2_te, c3_te]
    val_raw_segments = [seg for seg in val_raw_segments_all if len(seg) >= wc.input_len + wc.pred_len]
    val_times = build_val_times(val_raw_segments, wc, time_col=time_col)

    MP="Measured Polarization"; MP_LAG1="Measured Polarization_lag1"
    a = float(feat_std.get(MP_LAG1, 1.0) / targ_std[MP])
    b = float((feat_mu.get(MP_LAG1, 0.0) - targ_mu[MP]) / targ_std[MP])

    main_model = CNNBiLSTM(
        d_in=len(topk), d_cnn=64, cnn_layers=3,
        d_hidden=96, targets=targets,
        rnn_layers=2, rnn_dropout=0.10, head_dropout=0.20,
        feature_names=topk, mp_resid_anchors=[n for n in must_have if n in topk],
        use_mp_identity_skip=True, mp_skip_feature_name=MP_LAG1, mp_skip_affine=(a,b)
    )
    main_model = train_generic_model(
        main_model, dl_tr, dl_va, targets, epochs=120, lr=7e-4, patience=24,
        huber_delta=1.0, mp_weight=3.5, use_uncertainty=True
    )

    mu_np = targ_mu.values.astype(np.float32)
    sd_np = targ_std.values.astype(np.float32)
    metrics = evaluate_model(main_model, dl_va, targets, mu_np, sd_np)
    pd.DataFrame(sorted(metrics.items()), columns=["metric","value"]).to_csv(os.path.join(RESULTS_DIR, "metrics_final_cnnbilstm.csv"), index=False)

    print("\n[EVAL] CNN-BiLSTM (MP identity-skip)")
    for k,v in metrics.items():
        print(f"  {k:>28s}: {v:.6f}")

    plot_predictions_train_test_like_splits(
        main_model, dl_va, targets, mu_np, sd_np,
        train_cycles_raw=[c1_tr[['Time']+targets], c2_tr[['Time']+targets], c3_tr[['Time']+targets]],
        test_cycles_raw =[c1_te[['Time']+targets], c2_te[['Time']+targets], c3_te[['Time']+targets]],
        tag="cnnbilstm", val_times=val_times
    )

    quality_audit_and_plots(main_model, dl_va, targets, targ_mu, targ_std, model_name="CNNBiLSTM")

    print("\n[Extra Baselines] Transformer / TCN / LightGBM-like ...")
    df_tr_top = tr_top_segments
    df_va_top = va_top_segments

    ds_tr_b = ConcatDataset([SeqDataset(seg, topk, targets, wc) for seg in df_tr_top if len(seg) >= wc.input_len+wc.pred_len])
    ds_va_b = ConcatDataset([SeqDataset(seg, topk, targets, wc) for seg in df_va_top if len(seg) >= wc.input_len+wc.pred_len])
    dl_tr_b = DataLoader(ds_tr_b, batch_size=64, shuffle=True) if len(ds_tr_b) else None
    dl_va_b = DataLoader(ds_va_b, batch_size=64, shuffle=False) if len(ds_va_b) else None

    rows=[]
    e_curves = {}

    if dl_tr_b and dl_va_b:
        tfm = TransformerBaseline(d_in=len(topk), d_model=128, nhead=4, num_layers=2, dim_ff=256, targets=targets).to(DEVICE)
        tfm = train_generic_model(tfm, dl_tr_b, dl_va_b, targets, epochs=50, lr=8e-4, patience=12, mp_weight=3.0)
        m_tfm = evaluate_model(tfm, dl_va_b, targets, mu_np, sd_np); m_tfm["model"]="Transformer"; rows.append(m_tfm)
        e_curves["Transformer"] = collect_mp_abs_errors(tfm, dl_va_b, targ_mu, targ_std, targets)

        tcn = TCNBaseline(d_in=len(topk), channels=(64,64,64,64), targets=targets).to(DEVICE)
        tcn = train_generic_model(tcn, dl_tr_b, dl_va_b, targets, epochs=50, lr=8e-4, patience=12, mp_weight=3.0)
        m_tcn = evaluate_model(tcn, dl_va_b, targets, mu_np, sd_np); m_tcn["model"]="TCN"; rows.append(m_tcn)
        e_curves["TCN"] = collect_mp_abs_errors(tcn, dl_va_b, targ_mu, targ_std, targets)

        lstm = RNNBaseline(d_in=len(topk), hidden=96, rnn="lstm", targets=targets).to(DEVICE)
        lstm = train_generic_model(lstm, dl_tr_b, dl_va_b, targets, epochs=40, lr=8e-4, patience=10, use_uncertainty=True)
        m_lstm = evaluate_model(lstm, dl_va_b, targets, mu_np, sd_np); m_lstm["model"]="LSTM"; rows.append(m_lstm)
        e_curves["LSTM"] = collect_mp_abs_errors(lstm, dl_va_b, targ_mu, targ_std, targets)

        gru  = RNNBaseline(d_in=len(topk), hidden=96, rnn="gru",  targets=targets).to(DEVICE)
        gru  = train_generic_model(gru,  dl_tr_b, dl_va_b, targets, epochs=40, lr=8e-4, patience=10, use_uncertainty=True)
        m_gru = evaluate_model(gru, dl_va_b, targets, mu_np, sd_np); m_gru["model"]="GRU"; rows.append(m_gru)
        e_curves["GRU"] = collect_mp_abs_errors(gru, dl_va_b, targ_mu, targ_std, targets)

    # LightGBM-like
    pred_fn, Xte, Yte = train_lgbm_baseline(df_tr_top, df_va_top, topk, targets, wc)
    if pred_fn is not None:
        m_lgbm, Ytrue_dn, Yhat_dn = evaluate_tabular_predictor(pred_fn, Xte, Yte, targ_mu.values, targ_std.values, targets)
        m_lgbm["model"]="LightGBM_like"; rows.append(m_lgbm)
        mp_i = targets.index("Measured Polarization")
        e_curves["LightGBM_like"] = np.abs(Yhat_dn[:, mp_i] - Ytrue_dn[:, mp_i])
    else:
        print("[LightGBM-like] Skipped (no windows).")

    # Main model errors (for CDF overlay)
    e_curves["CNNBiLSTM"] = collect_mp_abs_errors(main_model, dl_va, targ_mu, targ_std, targets)
    plot_multi_baseline_mp_cdf(e_curves, fname="mp_error_cdf_multi.png")

    if rows:
        pd.DataFrame(rows).to_csv(os.path.join(RESULTS_DIR, "baselines_extra_metrics.csv"), index=False)

    print("\n[CV + DM] rolling-origin on current split ...")
    rolling_origin_cv_and_dm(main_model, df_tr_top, df_va_top, topk, targets, wc, targ_mu, targ_std)

    print("\n[Robustness] noise & downsample sweeps ...")
    robustness_suite(c1, c2, c3, targets, time_col, v_col, base_features, topk, wc,
                     noise_fracs=(0.0, 0.25, 0.5), ds_factors=(1,2,4), epochs=50)

    print("\n[Diagram] MP identity-skip schematic ...")
    draw_method_diagram_identity_skip("method_identity_skip.png")

    print("\nPipeline finished ✔  See 'results/' for:")
    print("  - Train/Test split graphs: split_*.png|svg|pdf|tiff")
    print("  - feature_ranking.csv + feature_importance_topXX.*  (train-only)")
    print("  - metrics_final_cnnbilstm.csv")
    print("  - cnnbilstm_PREDICTIONS_vs_GT.*  (clean prediction labels)")
    print("  - quality_audit_CNNBiLSTM.csv + QA plots (abs/normalized)")
    print("  - mp_error_cdf_multi.* (model vs baselines)")
    print("  - baselines_extra_metrics.csv")
    print("  - robustness_metrics.csv + robustness_mp_mae_heatmap.*")
    print("  - method_identity_skip.*")

# --- Run ---
if __name__ == "__main__":
    main()
