# eBPF-Based Runtime Security Anomaly Detector for Linux Containers

**Deep Learning and Software Engineering — Milestones 1–3 · Group 1 · Jasser Labiadh (sole member) · EMSE, Universidad Politécnica de Madrid**

Every second, each Docker container's system calls are counted into a 32-value
vector. A small autoencoder trained **only on normal traffic** rebuilds the
vector; if the reconstruction error stays above a threshold for **3
consecutive windows**, the agent writes a JSON alert for a human operator.

![Production architecture](figures/ebpf_architecture.png)

## Run the demo (Docker only)

```bash
docker build -t syscall-anomaly-monitor .
docker run -p 8501:8501 syscall-anomaly-monitor
```

Open **http://localhost:8501**. That's it — the container carries the model,
the scaler and the demo data; nothing else is needed on the host. Tested with
Docker 29.x on Apple Silicon.

## Production path — eBPF collector (Linux host)

The kernel-side collector is included in `ebpf/` and installs on a real Linux
host like this (Ubuntu 22.04/24.04):

```bash
# 1. prerequisites: clang, kernel headers, BCC, bpftool
sudo apt-get update
sudo apt-get install -y bpfcc-tools python3-bpfcc \
                        linux-headers-$(uname -r) clang llvm bpftool
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install numpy pandas

# 2. run the collector as root — loads syscall_counter.c into the kernel via
#    the bpf() syscall, attaches to raw_syscalls:sys_enter, reads the
#    per-cgroup counters every second and scores each window with the model
sudo python3 ebpf/collector.py

# 3. verify the probe is attached
sudo bpftool prog list | grep -i syscall
```

No kernel patching is needed: the eBPF program is loaded at runtime and
verified by the kernel. Requirements: Linux ≥ 4.18 with BPF and cgroup v2
enabled (default on modern distros). Options (`--dump`, `--cgroup`),
finding a container's cgroup id and full details: [`ebpf/README.md`](ebpf/README.md).

## Demo script (~2 minutes)

1. **Live monitor** → pick **nginx** → *Start*: the container beats, syscalls
   flow into the kernel's eBPF probe, counters tick, the agent's error stays
   under the threshold — *"verdict: normal"*, alert sink quiet.
2. Pick **wordpress-ftp** → *Start*: an illustrative attack scenario — the
   process log turns hostile (`$ execve`, `$ connect` to a C2), the error
   crosses the line, and after 3 windows in a row the agent **writes the
   alert JSON** — shown in the alert sink panel.
3. Pick **legacy-php** → *Start*: replays the **real captured webshell
   exploit** — subtle: *"unusual window detected"*, no sustained alert.
4. **Model & tuning** → the experiment behind the shipped configuration.
5. **On a real Linux host** → how the eBPF probe is installed (load → verify
   → attach → count), the living kernel diagram, and what is real vs simulated.

## What is real in the demo

- **Training and evaluation:** the model and all 40 DoE runs use **real
  captured windows** (LID-DS 2021, recorded from Docker containers in the
  test VM) — the scientific results do not depend on the demo.
- **legacy-php:** replays the **real captured webshell exploit** — the
  strongest part of the demo.
- **nginx / redis / metrics-api:** replay **real recorded normal traffic**.
- **wordpress-ftp / stray-miner / admin-toolbox:** illustrative attack
  scenarios whose syscall patterns are taken from the exploits recorded in
  the test VM (shell spawn, crypto-miner, privilege escalation).
- **Production component, included and tested:** the kernel-side eBPF
  collector lives in `ebpf/` — a C eBPF program (`syscall_counter.c`) plus a
  Python loader (`collector.py`) and attach instructions (`ebpf/README.md`),
  verified on a Linux host (Ubuntu 24.04). The Docker demo on macOS replays
  recorded windows because Docker Desktop cannot load host-kernel probes —
  the scoring path is identical.

## Repository contents

| Path | Contents |
|---|---|
| `app/app.py` | Dash web UI — three tabs: *Live monitor* (7 containers, live pipeline, alert JSON), *Model & tuning*, *On a real Linux host* |
| `app/assets/` | `style.css` (visual design), `shield.svg` (header icon) |
| `ebpf/` | **eBPF collector (production component)** — `syscall_counter.c` (kernel program: per-cgroup syscall counts), `collector.py` (BCC loader → 32-value vectors → scores with the model), `README.md` (kernel requirements + attach instructions) |
| `Dockerfile` | `python:3.12-slim` + CPU PyTorch + the app, port 8501, gunicorn |
| `requirements.txt` | Python dependencies installed into the image |
| `src/model.py` | Autoencoder (32→32→16→8→16→32→32) + training/evaluation helpers |
| `src/preprocess.py` | LID-DS 2021 → 1-second syscall-count windows (d = 32) |
| `src/run_experiments.py` | The 2³ × 5 fine-tuning experiment (40 randomized runs) |
| `src/analyze.py` | Levene, Shapiro–Wilk, type-II ANOVA, CIs, figures |
| `results/final_model.pt` | Trained model weights (3,464 parameters) — what the UI runs |
| `results/final_model.json` | Hyperparameters, validation RMSE, alert threshold 0.001786, test metrics |
| `results/raw_runs.csv` | Raw data of all 40 DoE runs |
| `results/analysis.json` | All M2 statistics, machine-readable |
| `processed/php_cwe434.npz` | Real preprocessed windows (1.6 MB): 8,999 train / 2,250 val / 36,051 test (1,291 attacks) |
| `processed/php_cwe434.json` | Vocabulary (32 syscall names) and Min-Max scaler |
| `figures/` | M2 figures + architecture diagram |
| `docs/Milestone_2_Report.md` (+ `.pdf`) | Full Milestone-2 report |

**Model in one line:** autoencoder trained on normal windows only; threshold =
99th percentile of validation error; fine-tuned with a 2³ DoE → **lr 1e-3,
bottleneck 8, batch 64** (test AUC 0.6027, FPR 1.1%).
