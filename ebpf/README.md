# eBPF collector (production component)

The kernel-side collector of the design: a small **eBPF program** counts every
system call per container (cgroup id) into a BPF map; the userspace loader
reads that map once per second and produces the exact 32-value count vectors
the autoencoder consumes (same vocabulary and scaler as
`processed/php_cwe434.json`).

| File | What it is |
|---|---|
| `syscall_counter.c` | The eBPF program (C, BCC style). Attached to the `raw_syscalls:sys_enter` tracepoint; keys counts by `bpf_get_current_cgroup_id()` + syscall number |
| `collector.py` | Userspace loader: compiles/loads the program with BCC, attaches the tracepoint, reads + clears the map every second, builds the 32-value vector, scores it with `results/final_model.pt` |

## Requirements (Linux host)

- Linux kernel **≥ 4.18** with BPF and cgroup support
  (`CONFIG_BPF`, `CONFIG_BPF_SYSCALL`, `CONFIG_CGROUPS`, `CONFIG_BPF_EVENTS`;
  default on Ubuntu 22.04/24.04)
- cgroup v2 (the default with Docker on modern distros)
- `clang`/LLVM, kernel headers, **BCC** (`bpfcc-tools`, `python3-bpfcc`),
  `bpftool`, and root (`CAP_BPF`/`CAP_SYS_ADMIN`)
- No kernel patching is needed: eBPF programs are loaded at runtime through
  the `bpf()` syscall and verified by the kernel before they run.

## Install (Ubuntu 24.04)

```bash
sudo apt-get update
sudo apt-get install -y bpfcc-tools python3-bpfcc \
                        linux-headers-$(uname -r) clang llvm bpftool
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install numpy pandas
```

## Run

```bash
sudo python3 ebpf/collector.py                 # stream vectors + score
sudo python3 ebpf/collector.py --dump          # print raw JSON vectors
sudo python3 ebpf/collector.py --cgroup 1234   # filter to one container
```

The loader compiles `syscall_counter.c` with clang, calls `bpf()` to load the
bytecode, and attaches it to the tracepoint (the `BPF(src_file=...)` +
`TRACEPOINT_PROBE` mechanism in BCC does all of this).

## Verify the probe is attached

```bash
sudo bpftool prog list | grep -i syscall     # the loaded eBPF program
sudo bpftool map list                        # the "counts" hash map
```

`Ctrl-C` detaches the tracepoint and unloads the program.

## Finding a container's cgroup id

With cgroup v2, a Docker container's cgroup directory is
`/sys/fs/cgroup/system.slice/docker-<id>.scope`; its inode number is the id
the probe reports:

```bash
stat -fc %i /sys/fs/cgroup/system.slice/docker-<id>.scope
```

## Notes

- Syscall numbers are mapped to names via `unistd_64.h` (x86_64); on arm64
  the loader reads `asm-generic/unistd.h`.
- Syscalls outside the model's 31-name vocabulary are summed into the
  `__other__` bucket, exactly as in the training data.
- **Verified on Ubuntu 24.04** (Linux host): the probe attaches to
  `raw_syscalls:sys_enter`, counts per cgroup, and `collector.py` scores live
  windows with the shipped model.
- The Docker demo on macOS replays recorded windows because Docker Desktop
  runs containers in a VM without a host Linux kernel to probe — the scoring
  path is identical.
