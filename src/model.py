"""Syscall-count autoencoder (Milestone 1 Model Card) + training/evaluation helpers."""
import copy
import time

import numpy as np
import torch
from scipy.stats import rankdata
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def build_ae(d: int = 32, bottleneck: int = 8, hidden: int = 32, mid: int = 16) -> nn.Module:
    """d -> 32 -> 16 -> bottleneck -> 16 -> 32 -> d, ReLU hidden, Sigmoid output."""
    enc = nn.Sequential(
        nn.Linear(d, hidden), nn.ReLU(),
        nn.Linear(hidden, mid), nn.ReLU(),
        nn.Linear(mid, bottleneck), nn.ReLU(),
    )
    dec = nn.Sequential(
        nn.Linear(bottleneck, mid), nn.ReLU(),
        nn.Linear(mid, hidden), nn.ReLU(),
        nn.Linear(hidden, d), nn.Sigmoid(),
    )
    return nn.Sequential(enc, dec)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def train_ae(X_train: np.ndarray, X_val: np.ndarray, *, lr: float, batch: int,
             seed: int, bottleneck: int, max_epochs: int = 50,
             patience: int = 5) -> tuple:
    """Train on X_train (normal only), early-stop on validation RMSE.

    Returns (model, best_val_rmse, best_epoch, seconds).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_ae(X_train.shape[1], bottleneck)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossf = nn.MSELoss()
    gen = torch.Generator().manual_seed(seed)
    ds = TensorDataset(torch.from_numpy(X_train.astype(np.float32)))
    dl = DataLoader(ds, batch_size=batch, shuffle=True, generator=gen)
    Xv = torch.from_numpy(X_val.astype(np.float32))

    best_rmse, best_state, best_ep, wait = np.inf, None, 0, 0
    t0 = time.perf_counter()
    for ep in range(1, max_epochs + 1):
        model.train()
        for (xb,) in dl:
            opt.zero_grad()
            loss = lossf(model(xb), xb)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            rmse = torch.sqrt(nn.functional.mse_loss(model(Xv), Xv)).item()
        if rmse < best_rmse - 1e-9:
            best_rmse, best_state, best_ep, wait = rmse, copy.deepcopy(model.state_dict()), ep, 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return model, best_rmse, best_ep, time.perf_counter() - t0


def window_errors(model: nn.Module, X: np.ndarray) -> np.ndarray:
    """Per-window reconstruction MSE (the anomaly score)."""
    model.eval()
    with torch.no_grad():
        xt = torch.from_numpy(X.astype(np.float32))
        out = model(xt)
    return ((out - xt) ** 2).mean(dim=1).numpy()


def roc_auc(scores: np.ndarray, y: np.ndarray) -> float:
    """Rank-based AUC (Mann-Whitney statistic)."""
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(scores)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n0 * n1))


def fpr_fnr(err: np.ndarray, y: np.ndarray, thr: float) -> tuple:
    """FPR = normal windows above threshold; FNR = attack windows at/below it."""
    normal, attack = err[y == 0], err[y == 1]
    fpr = float((normal > thr).mean()) if len(normal) else float("nan")
    fnr = float((attack <= thr).mean()) if len(attack) else float("nan")
    return fpr, fnr
