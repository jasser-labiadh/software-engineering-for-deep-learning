"""Run the 2^3 full-factorial fine-tuning experiment (8 treatments x N seeds).

Usage:
    python src/run_experiments.py --npz processed/<scenario>.npz --out results/raw_runs.csv
    optional: --seeds 1,2,3,4,5 --epochs 50 --tag CVE-2014-6271
"""
import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np

from model import fpr_fnr, n_params, roc_auc, train_ae, window_errors

GRID = {
    "lr": [1e-4, 1e-3],
    "bottleneck": [8, 16],
    "batch": [64, 256],
}
META_SEED = 2026


def load_data(npz_path: str):
    z = np.load(npz_path)
    meta = json.loads(Path(npz_path).with_suffix(".json").read_text())
    lo = np.array(meta["scaler"]["min"], dtype=np.float64)
    hi = np.array(meta["scaler"]["max"], dtype=np.float64)

    def scale(x):
        return (x.astype(np.float64) - lo) / (hi - lo)

    return (scale(z["train_X"]), scale(z["val_X"]),
            scale(z["test_X"]), z["test_y"], meta)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="1,2,3,4,5")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    X_train, X_val, X_test, y_test, meta = load_data(args.npz)
    print(f"scenario={meta['scenario']} d={meta['d']} | windows: "
          f"train={X_train.shape[0]} val={X_val.shape[0]} "
          f"test={X_test.shape[0]} (attack={int(y_test.sum())})")

    jobs = list(itertools.product(GRID["lr"], GRID["bottleneck"],
                                  GRID["batch"], seeds))
    rng = np.random.default_rng(META_SEED)
    jobs = [jobs[i] for i in rng.permutation(len(jobs))]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["run", "lr", "bottleneck", "batch", "seed",
              "auc", "fpr", "fnr", "val_rmse", "epochs", "train_s", "params"]
    with out_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        f.flush()
        for i, (lr, bn, bs, seed) in enumerate(jobs, 1):
            model, val_rmse, ep, secs = train_ae(
                X_train, X_val, lr=lr, batch=bs, seed=seed,
                bottleneck=bn, max_epochs=args.epochs)
            err_val = window_errors(model, X_val)
            thr = float(np.percentile(err_val, 99))
            err_test = window_errors(model, X_test)
            auc = roc_auc(err_test, y_test)
            fpr, fnr = fpr_fnr(err_test, y_test, thr)
            w.writerow(dict(run=i, lr=lr, bottleneck=bn, batch=bs, seed=seed,
                             auc=f"{auc:.6f}", fpr=f"{fpr:.6f}",
                             fnr=f"{fnr:.6f}", val_rmse=f"{val_rmse:.6f}",
                             epochs=ep, train_s=f"{secs:.1f}",
                             params=n_params(model)))
            f.flush()
            print(f"[{i:2d}/{len(jobs)}] lr={lr:g} bn={bn:2d} bs={bs:3d} "
                  f"seed={seed} -> AUC={auc:.4f} FPR={fpr:.3f} FNR={fnr:.3f} "
                  f"ep={ep} {secs:.0f}s")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
