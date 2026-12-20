"""Preprocess a LID-DS 2021 scenario into 1-second syscall-count windows (d=32).

Usage:
    python src/preprocess.py <scenario_dir> <out_npz> [--name NAME]

scenario_dir: extracted scenario folder with training/ validation/ test/ dirs,
each holding per-recording .zip files (LID-DS 2021 format: <name>.sc, .json).
Output: one .npz with integer count matrices per split + labels, and a sidecar
.json with vocabulary, Min-Max scaler parameters and per-recording stats.
"""
import argparse
import json
import os
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

NS_PER_SEC = 1_000_000_000
TOP_K = 31                     # + "__other__" bucket -> d = 32
OTHER = "__other__"
SPLIT_DIRS = {
    "train": ("training", "train"),
    "val": ("validation", "val"),
    "test": ("test", "test"),
}


def find_split_dir(scenario_dir: Path, keys) -> Path:
    for child in sorted(scenario_dir.iterdir()):
        if child.is_dir() and any(k in child.name.lower() for k in keys):
            return child
    raise FileNotFoundError(f"No {keys} dir in {scenario_dir}")


def read_sc(zip_path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(zip_path) as zf:
        sc = next(n for n in zf.namelist() if n.endswith(".sc"))
        with zf.open(sc) as fh:
            return pd.read_csv(
                fh, sep=" ", header=None, usecols=[0, 5, 6],
                names=["ts_ns", "name", "dir"], engine="c",
                dtype={"ts_ns": "int64"}, on_bad_lines="skip",
            )


def read_meta(zip_path: Path) -> dict:
    with zipfile.ZipFile(zip_path) as zf:
        js = next(n for n in zf.namelist() if n.endswith(".json"))
        with zf.open(js) as fh:
            return json.loads(fh.read().decode("utf-8").replace("'", '"'))


def time_bounds(meta: dict):
    """Return (warmup_end_unix_s, recording_time_s, first_exploit_unix_s).

    LID-DS 2021 metadata stores *absolute* unix timestamps in seconds.
    """
    t = meta.get("time", {})
    warmup = t.get("warmup_end", {}).get("absolute")
    total = meta.get("recording_time")
    exploits = [
        e["absolute"] for e in t.get("exploit", [])
        if isinstance(e, dict) and e.get("absolute") is not None
    ]
    first_exploit = min(exploits) if exploits else None
    return warmup, total, first_exploit


def is_normal_recording(meta: dict) -> bool:
    return any(c.get("role") == "normal" for c in meta.get("container", []))


def parse_recording(zip_path: Path):
    """Return (uniq_names, dense[sec x name], start_s, end_s, exploit_s) or None."""
    meta = read_meta(zip_path)
    if not is_normal_recording(meta) and not meta.get("exploit"):
        return None
    df = read_sc(zip_path)
    if df.empty:
        return None
    t0_ns = int(df["ts_ns"].to_numpy(dtype=np.int64).min())
    entries = df[df["dir"].astype(str) == ">"]
    if entries.empty:
        return None
    ts = entries["ts_ns"].to_numpy(dtype=np.int64)
    sec = (ts - t0_ns) // NS_PER_SEC
    codes, uniq = pd.factorize(entries["name"])
    width = len(uniq)
    secs = int(sec.max()) + 1
    combined = sec.astype(np.int64) * width + codes
    dense = np.bincount(combined, minlength=secs * width).reshape(secs, width)
    warmup_abs, duration, exploit_abs = time_bounds(meta)
    t0_sec = t0_ns / 1e9
    if warmup_abs is None:
        warmup_abs = t0_sec
    start = max(0, int(np.floor(warmup_abs - t0_sec)))
    if duration is None:
        duration = float(secs)
    end = min(secs, int(np.ceil(duration)))
    if end <= start:
        return None
    exploit = None
    if exploit_abs is not None:
        exploit = int(np.floor(exploit_abs - t0_sec))
    return uniq.astype(str), dense.astype(np.int32), start, end, exploit


def _parse_one(zpath_str: str):
    z = Path(zpath_str)
    try:
        r = parse_recording(z)
    except Exception as e:  # noqa: BLE001
        return z.stem, None, f"error: {e}"
    if r is None:
        return z.stem, None, "idle/empty"
    uniq, dense, start, end, exploit = r
    return z.stem, (uniq, dense, start, end, exploit), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenario_dir")
    ap.add_argument("out_npz")
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    scenario_dir = Path(args.scenario_dir)
    name = args.name or scenario_dir.name

    parsed = {}
    n_workers = min(8, os.cpu_count() or 1)
    for split, keys in SPLIT_DIRS.items():
        d = find_split_dir(scenario_dir, keys)
        zips = sorted(p for p in d.glob("**/*.zip") if "__MACOSX" not in str(p))
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            results = list(ex.map(_parse_one, [str(z) for z in zips], chunksize=4))
        recs = []
        for stem, payload, why in results:
            if payload is None:
                print(f"skip {stem}: {why}")
            else:
                recs.append((stem, *payload))
        if not recs:
            sys.exit(f"no usable recordings in {d}")
        parsed[split] = recs
        print(f"{split}: {len(recs)}/{len(zips)} recordings usable")

    freq = {}
    for _, uniq, dense, _, _, _ in parsed["train"]:
        for nm, tot in zip(uniq, dense.sum(axis=0)):
            freq[nm] = freq.get(nm, 0) + int(tot)
    vocab = sorted(freq, key=freq.get, reverse=True)[:TOP_K]

    def to_windows(recs):
        rows, labels, rec_idx = [], [], []
        attack_windows = 0
        for i, (rname, uniq, dense, start, end, exploit) in enumerate(recs):
            colmap = {nm: j for j, nm in enumerate(uniq) if nm in vocab}
            other_cols = [j for j, nm in enumerate(uniq) if nm not in vocab]
            exp_off = None if exploit is None else int(np.floor(exploit))
            for s in range(start, end):
                vec = np.zeros(len(vocab) + 1, dtype=np.int64)
                for nm, j in colmap.items():
                    vec[vocab.index(nm)] = dense[s, j]
                if other_cols:
                    vec[-1] = dense[s, other_cols].sum()
                y = 1 if (exp_off is not None and s >= exp_off) else 0
                rows.append(vec)
                labels.append(y)
                rec_idx.append(i)
                attack_windows += y
        return np.array(rows), np.array(labels), np.array(rec_idx), attack_windows

    out = {}
    rec_table = []
    for split, recs in parsed.items():
        X, y, ridx, aw = to_windows(recs)
        out[f"{split}_X"] = X.astype(np.int32)
        if split != "train":
            out[f"{split}_y"] = y.astype(np.int8)
        out[f"{split}_rec"] = ridx.astype(np.int32)
        for rname, uniq, dense, start, end, exploit in recs:
            rec_table.append(dict(split=split, recording=rname,
                                  start_s=start, end_s=end,
                                  exploit_s=exploit))
        print(f"{split}: {X.shape[0]} windows ({aw} attack)")

    train_X = out["train_X"].astype(np.float64)
    scaler_min = train_X.min(axis=0)
    scaler_max = train_X.max(axis=0)
    scaler_max = np.where(scaler_max <= scaler_min, scaler_min + 1.0, scaler_max)

    meta = dict(
        scenario=name, vocab=vocab + [OTHER], d=len(vocab) + 1,
        scaler=dict(min=scaler_min.tolist(), max=scaler_max.tolist()),
        recordings=rec_table,
        train_windows=int(out["train_X"].shape[0]),
        val_windows=int(out["val_X"].shape[0]),
        test_windows=int(out["test_X"].shape[0]),
        test_attack_windows=int(out["test_y"].sum()),
    )
    Path(args.out_npz).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out_npz, **out)
    with open(Path(args.out_npz).with_suffix(".json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"saved {args.out_npz} (d={meta['d']})")


if __name__ == "__main__":
    main()
