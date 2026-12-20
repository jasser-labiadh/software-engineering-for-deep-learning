"""Generate the production-architecture figure with the `diagrams` library.

Requires: pip install diagrams  +  graphviz on PATH.
Output: figures/ebpf_architecture.png
"""
from pathlib import Path

from diagrams import Cluster, Diagram, Edge
from diagrams.generic.blank import Blank
from diagrams.onprem.client import User
from diagrams.onprem.container import Docker
from diagrams.onprem.monitoring import Grafana

OUT = Path(__file__).resolve().parents[1] / "figures" / "ebpf_architecture"

graph_attr = {
    "fontsize": "22",
    "bgcolor": "white",
    "splines": "spline",
    "pad": "0.4",
}

with Diagram("Container Syscall Monitor - production view",
             filename=str(OUT.with_suffix("")), show=False,
             direction="LR", outformat="png", graph_attr=graph_attr):

    with Cluster("Linux kernel"):
        probes = Blank("eBPF probes on\nsyscall tracepoints\n(verifier-checked)")
        maps = Blank("eBPF maps\nper-cgroup syscall\ncounters (32 counts)")

    with Cluster("user space"):
        with Cluster("Docker containers (cgroup ids)"):
            nginx = Docker("nginx")
            redis = Docker("redis")
            app = Docker("python app")

        with Cluster("security agent - this repo"):
            collect = Blank("every 1 second:\nread this container's\n32 counts")
            score = Blank("autoencoder:\nreconstruction error")
            decide = Blank("threshold x 3\nconsecutive windows\n-> JSON alert")

        siem = Grafana("SIEM")
        human = User("operator decides\n(no auto-kill)")

    [nginx, redis, app] >> Edge(label="syscalls") >> probes
    probes >> Edge(label="count into") >> maps
    maps >> Edge(label="read once per second") >> collect
    collect >> score >> decide
    decide >> Edge(label="alert") >> siem
    siem >> human

print(f"wrote {OUT.with_suffix('.png')}")
