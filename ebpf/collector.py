#!/usr/bin/env python3
"""eBPF syscall collector — turns kernel-side eBPF counters into model input.

Loads syscall_counter.c into the Linux kernel with BCC (clang compiles the C,
the loader calls bpf() to load the bytecode), attaches it to the
raw_syscalls:sys_enter tracepoint, and every second converts the per-cgroup
counters in the BPF map into the 32-value count vector the autoencoder expects
(same vocabulary and Min-Max scaler as processed/php_cwe434.json), then scores
it with the shipped model.

Run on a Linux host with root (see README.md in this folder):
    sudo python3 ebpf/collector.py                 # stream vectors + score
    sudo python3 ebpf/collector.py --dump          # print raw JSON only
    sudo python3 ebpf/collector.py --cgroup 1234   # filter to one container

Requires: Linux >= 4.18 (bpf_get_current_cgroup_id), BCC, kernel headers.
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

from bcc import BPF

BASE = Path(__file__).resolve().parents[1]
SRC = Path(__file__).resolve().with_name("syscall_counter.c")

# syscall-number -> name lookup.  The model was trained on syscall *names*;
# the eBPF program counts *numbers* (cheap, no string handling in the kernel).
UNISTD_HEADERS = [
    "/usr/include/x86_64-linux-gnu/asm/unistd_64.h",
    "/usr/include/asm/unistd_64.h",
    "/usr/include/asm-generic/unistd.h",
]


def syscall_names():
    names = {}
    for path in UNISTD_HEADERS:
        p = Path(path)
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            if line.startswith("#define __NR_"):
                parts = line.split()
                if len(parts) == 3 and parts[2].isdigit():
                    names[int(parts[2])] = parts[1][len("__NR_"):]
        if names:
            break
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=float, default=1.0)
    ap.add_argument("--cgroup", type=int, default=None)
    ap.add_argument("--dump", action="store_true",
                    help="print vectors as JSON only (no scoring)")
    args = ap.parse_args()

    meta = json.loads((BASE / "processed/php_cwe434.json").read_text())
    vocab = meta["vocab"]                       # 32 names, last = "__other__"
    lo = meta["scaler"]["min"]
    hi = meta["scaler"]["max"]
    id_to_name = syscall_names()
    name_to_col = {n: i for i, n in enumerate(vocab[:-1])}
    other_col = len(vocab) - 1

    bpf = BPF(src_file=str(SRC))                # compiles + loads via bpf()
    counts = bpf["counts"]                      # the BPF hash map

    print(f"eBPF probe attached to raw_syscalls:sys_enter — counting per "
          f"cgroup every {args.interval:g}s (Ctrl-C to stop)", flush=True)

    model = threshold = None
    if not args.dump:
        import numpy as np
        import torch
        sys.path.insert(0, str(BASE))
        from src.model import build_ae, window_errors

        model = build_ae(d=32, bottleneck=8)
        model.load_state_dict(torch.load(BASE / "results/final_model.pt",
                                         map_location="cpu",
                                         weights_only=True))
        model.eval()
        threshold = float(json.loads(
            (BASE / "results/final_model.json").read_text())["threshold_99pct"])

    try:
        while True:
            time.sleep(args.interval)
            per_cgroup = defaultdict(lambda: [0] * len(vocab))
            for key, value in list(counts.items()):
                cg = key.cgroup_id.value
                if args.cgroup is not None and cg != args.cgroup:
                    continue
                col = name_to_col.get(id_to_name.get(key.syscall_id.value))
                per_cgroup[cg][other_col if col is None else col] += value.value
            counts.clear()

            for cg, vec in per_cgroup.items():
                if args.dump:
                    print(json.dumps({"cgroup_id": cg, "vector": vec}),
                          flush=True)
                    continue
                import numpy as np
                x = (np.array(vec, dtype=np.float64) - np.array(lo)) / (
                    np.array(hi) - np.array(lo))
                err = float(window_errors(model, x[None, :])[0])
                verdict = "UNUSUAL" if err > threshold else "normal"
                print(f"cgroup {cg} · error {err:.6f} · {verdict}", flush=True)
    except KeyboardInterrupt:
        print("\ndetached — eBPF program unloaded")


if __name__ == "__main__":
    main()
