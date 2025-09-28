# -*- coding: utf-8 -*-
"""
Energy Forecast (LSTM, residual target) - runnable script
Usage (Kaggle):
    python /kaggle/working/lstm-energy-forecast.py
"""

import os, argparse, numpy as np, pandas as pd
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch import amp

# ----------------- ARGS -----------------
def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--csv_path", type=str,
                   default="/kaggle/input/vuong123/MAC000299_lstm_features.csv")
    p.add_argument("--input_steps", type=int, default=576)
    p.add_argument("--horizon", type=int, default=24)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    return p.parse_args()

# ----------------- DATA UTILS -----------------
def clean_and_make_features(csv_path):
    dtypes = {
        "energy_kwh":"float32","hour":"int8","minute":"int8","dow":"int8","weekofyear":"int16","month":"int8",
        "sin_hour":"float32","cos_hour":"float32","sin_dow":"float32","cos_dow":"float32","sin_month":"float32",
        "lag_1":"float32","lag_2":"float32","lag_24":"float32","lag_48":"float32","lag_96":"float32",
        "rollmean_3":"float32","rollstd_3":"float32","rollmean_24":"float32","rollstd_24":"float32",
        "rollmean_48":"float32","rollstd_48":"float32","std0u":"float32",
        "Acorn":"category","Acorn_grouped":"category","file":"category"
    }
    df = pd.read_csv(csv_path, parse_dates=["tstp"], dtype=dtypes)
    df.columns = df.columns.str.strip()
    df = df.sort_values("tstp").reset_index(drop=True)
    # drop unused, one-hot if exists
    df = df.drop(columns=["file"], errors="ignore")
    cat_cols = [c for c in ["Acorn","Acorn_grouped"] if c in df.columns]
    if cat_cols:
        df = pd.get_dummies(df, columns=cat_cols, drop_first=True, dtype=np.float32)
    # select features (exclude timestamp), coerce numeric
    feature_cols = [c for c in df.columns if c != "tstp"]
    non_numeric = df[feature_cols].select_dtypes(exclude=["number"]).columns.tolist()
    if non_numeric:
        def _to_num(s):
            s = s.astype(str).str.replace(",", "", regex=False).str.strip()
            return pd.to_numeric(s, errors="coerce")
        df[non_numeric] = df[non_numeric].apply(_to_num)
    df[feature_cols] = df[feature_cols].fillna(0.0).astype("float32")
    eidx = feature_cols.index("energy_kwh")
    X = df[feature_cols].to_numpy(copy=False)  # float32
    return X, eidx

def make_windows(arr, input_steps, horizon, eidx):
    T, F = arr.shape
    N = T - input_steps - horizon + 1
    Xwin = np.zeros((N, input_steps, F), dtype=np.float32)
    Yres = np.zeros((N, horizon), dtype=np.float32)
    for i in range(N):
        Xwin[i] = arr[i:i+input_steps]
        y_future = arr[i+input_steps:i+input_steps+horizon, eidx]
        y_last   = arr[i+input_steps-horizon:i+input_steps, eidx]
        Yres[i] = y_future - y_last
    return Xwin, Yres

class WinDS(Dataset):
    def __init__(self, X, Y): self.X, self.Y = X, Y
    def __len__(self): return len(self.X)
    def __getitem__(self, i):
        import torch
        return torch.from_numpy(self.X[i]), torch.from_numpy(self.Y[i])

# ----------------- MODEL -----------------
class BetterLSTM(nn.Module):
    def __init__(self, in_feat, hidden=128, layers=2, horizon=24, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(in_feat, hidden, num_layers=layers,
                            batch_first=True, dropout=(dropout if layers>1 else 0.0))
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(),
                                  nn.Linear(hidden, horizon))
    def forward(self, x):                  # (B,T,F)
        _, (h, _) = self.lstm(x)          # h: (layers,B,H)
        h = h[-1]                         # (B,H)
        return self.head(h)               # (B,HORIZON)

# ----------------- TRAIN/EVAL -----------------
def train_main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    X, EIDX = clean_and_make_features(args.csv_path)
    Xwin, Yres = make_windows(X, args.input_steps, args.horizon, EIDX)

    N = len(Xwin); split = int(N*0.9)  # giữ cố định 90/10; đổi nếu muốn
    Xtr, Ytr = Xwin[:split].astype("float32"), Yres[:split].astype("float32")
    Xva, Yva = Xwin[split:].astype("float32"), Yres[split:].astype("float32")

    pin = (device=="cuda")
    train_loader = DataLoader(WinDS(Xtr, Ytr), batch_size=args.batch, shuffle=True,
                              num_workers=0, pin_memory=pin)
    val_loader   = DataLoader(WinDS(Xva, Yva), batch_size=args.batch, shuffle=False,
                              num_workers=0, pin_memory=pin)

    model = BetterLSTM(in_feat=Xtr.shape[-1], hidden=128, layers=2,
                       horizon=args.horizon, dropout=0.1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)
    loss_fn = nn.L1Loss()
    scaler = amp.GradScaler("cuda", enabled=(device=="cuda"))

    best, no_imp = float("inf"), 0
    EPOCHS, PATIENCE = args.epochs, args.patience
    print(f"Train on {len(Xtr)} windows, validate on {len(Xva)}")

    for ep in range(1, EPOCHS+1):
        model.train(); tr_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)  # xóa grad cũ
            with amp.autocast("cuda", enabled=(device=="cuda")):
                pred = model(xb)
                loss = loss_fn(pred, yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer); scaler.update()
            scheduler.step()
            tr_loss += loss.item() * xb.size(0)
        tr_loss /= len(train_loader.dataset)

        # validate
        model.eval(); va_se = 0.0; n = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                with amp.autocast("cuda", enabled=(device=="cuda")):
                    pred = model(xb)
                    l = loss_fn(pred, yb)
                va_se += l.item() * xb.size(0); n += xb.size(0)
        va_loss = va_se / n
        print(f"Epoch {ep:02d} | train {tr_loss:.4f} | valid {va_loss:.4f}")

        if va_loss < best - 1e-4:
            best, no_imp = va_loss, 0
            torch.save(model.state_dict(), "/kaggle/working/best_lstm.pt")
        else:
            no_imp += 1
            if no_imp >= PATIENCE:
                print("Early stop."); break

    print("Best valid:", best)

    # ---- Plot quick (cuối val) ----
    import matplotlib.pyplot as plt
    model.eval()
    all_pred_res, all_true_res, all_last = [], [], []
    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(device), yb.to(device)
            with amp.autocast("cuda", enabled=(device=="cuda")):
                yhat_res = model(xb)
            y_last = xb[:, -args.horizon:, EIDX]
            all_pred_res.append(yhat_res.float().cpu().numpy())
            all_true_res.append(yb.float().cpu().numpy())
            all_last.append(y_last.float().cpu().numpy())
    pred_res = np.concatenate(all_pred_res); true_res = np.concatenate(all_true_res); y_last = np.concatenate(all_last)
    yhat_abs = y_last + pred_res; y_abs = y_last + true_res
    mae = np.mean(np.abs(yhat_abs - y_abs)); rmse = np.sqrt(np.mean((yhat_abs - y_abs)**2))
    print(f"[VALID] Absolute MAE: {mae:.4f} | RMSE: {rmse:.4f}")

    idx = -1
    plt.figure(figsize=(8,4))
    plt.plot(y_abs[idx], label="Thực tế (abs)")
    plt.plot(yhat_abs[idx], label="Dự báo (abs)")
    plt.title(f"Dự báo {args.horizon} bước (cửa sổ cuối) | MAE={np.mean(np.abs(yhat_abs[idx]-y_abs[idx])):.3f}")
    plt.xlabel("Bước tương lai"); plt.ylabel("energy_kwh"); plt.legend(); plt.grid(True, alpha=0.3)
    out_png = "/kaggle/working/forecast_last_window.png"
    plt.tight_layout(); plt.savefig(out_png, dpi=150)
    print("Saved plot:", out_png)

if __name__ == "__main__":
    args = get_args()
    train_main(args)
