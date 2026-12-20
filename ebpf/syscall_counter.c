// SPDX-License-Identifier: GPL-2.0
//
// syscall_counter.c — eBPF program: counts system calls per container.
//
// Attached to the raw_syscalls:sys_enter tracepoint (fires on every system
// call made by any process on the host). For each call it increments a
// counter in a BPF hash map keyed by (cgroup_id, syscall_id):
//
//   cgroup_id   = bpf_get_current_cgroup_id() — one id per container
//   syscall_id  = __NR_* syscall number (args->id)
//
// The userspace loader (collector.py) compiles this file with clang, loads
// the bytecode into the kernel via the bpf() syscall, and reads + clears the
// map once per second to build the 32-value count vectors the autoencoder
// consumes. See README.md in this folder for kernel requirements.

#include <uapi/linux/ptrace.h>

struct key_t {
    u64 cgroup_id;
    u32 syscall_id;
};

BPF_HASH(counts, struct key_t, u64, 65536);

TRACEPOINT_PROBE(raw_syscalls, sys_enter) {
    struct key_t key = {};
    key.cgroup_id = bpf_get_current_cgroup_id();
    key.syscall_id = args->id;

    u64 *val = counts.lookup(&key);
    if (val) {
        (*val)++;
    } else {
        u64 one = 1;
        counts.update(&key, &one);
    }
    return 0;
}
