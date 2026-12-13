#!/usr/bin/env python3
"""v4 OpenMP study: strong scaling and loop schedules from one Google Benchmark JSON file.

    ./build/usbf_bench --benchmark_filter='scaling|schedule' \
        --benchmark_out=docs/bench/v4_scaling.json --benchmark_out_format=json
    python3 scripts/scaling_report.py docs/bench/v4_scaling.json --out docs/bench/scaling_tables.md

Uses the minimum over repetitions. Speed-up S(p) = T(1)/T(p), efficiency E = S/p and the
Karp-Flatt experimentally determined serial fraction e = (1/S - 1/p) / (1 - 1/p).
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABELS = {"das_v3": "DAS, v3 kernel", "das_v0": "DAS, v0 kernel", "mv": "MV (v3 delay engine)",
          "slsc": "SLSC (v3 delay engine)"}


def load(path):
    data = json.loads(path.read_text())
    data.get("context", {}).pop("host_name", None)
    path.write_text(json.dumps(data, indent=1) + "\n")
    best = {}
    for b in data["benchmarks"]:
        if b.get("run_type") == "aggregate" and b.get("aggregate_name") != "min":
            continue
        name = re.sub(r"/(min_time:[^/]+|real_time|repeats:\d+)", "", b.get("run_name", b["name"]))
        t = b["real_time"]
        if b.get("run_type") == "aggregate" or name not in best or t < best[name]:
            best[name] = t
    return data.get("context", {}), best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("json", type=Path)
    ap.add_argument("--out", type=Path, default=Path("docs/bench/scaling_tables.md"))
    ap.add_argument("--fig", type=Path, default=Path("docs/bench/scaling.png"))
    a = ap.parse_args()
    ctx, t = load(a.json)

    scal = defaultdict(dict)
    for name, ms in t.items():
        m = re.match(r"scaling/([^/]+)/threads:(\d+)$", name)
        if m:
            scal[m.group(1)][int(m.group(2))] = ms
    lines = ["### Strong scaling (min of 5 repetitions)", "",
             "| Workload | Threads | Time [ms] | Speed-up | Efficiency | Karp-Flatt serial fraction |",
             "|---|---|---|---|---|---|"]
    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    pmax = 1
    for key in ["das_v0", "das_v3", "mv", "slsc"]:
        if key not in scal:
            continue
        row = scal[key]
        t1 = row[1]
        ps = sorted(row)
        pmax = max(pmax, ps[-1])
        for p in ps:
            s = t1 / row[p]
            kf = "–" if p == 1 else f"{(1 / s - 1 / p) / (1 - 1 / p):.3f}"
            lines.append(f"| {LABELS.get(key, key)} | {p} | {row[p]:.1f} | {s:.2f}× | {100 * s / p:.0f} % | {kf} |")
        ax.plot(ps, [t1 / row[p] for p in ps], marker="o", label=LABELS.get(key, key))
    ax.plot([1, pmax], [1, pmax], "k--", lw=0.8, label="ideal")
    ax.set_xlabel("OpenMP threads")
    ax.set_ylabel("Speed-up vs 1 thread")
    ax.set_xticks(range(1, pmax + 1))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title(f"Strong scaling, {ctx.get('num_cpus', '?')}-core VM")
    fig.tight_layout()
    fig.savefig(a.fig, dpi=130)

    sched = defaultdict(dict)
    for name, ms in t.items():
        m = re.match(r"schedule/([^/]+)/([^/]+)$", name)
        if m:
            sched[m.group(1)][m.group(2)] = ms
    if sched:
        methods = sorted({m for v in sched.values() for m in v})
        ref = sched.get("dynamic_4", {})
        lines += ["", f"### Loop schedule ({ctx.get('num_cpus', '?')} threads)", "",
                  "| Schedule | " + " | ".join(f"{m} [ms]" for m in methods) + " |",
                  "|---" * (len(methods) + 1) + "|"]
        order = ["static", "static_1", "dynamic_1", "dynamic_4", "dynamic_64", "guided"]
        for s in [o for o in order if o in sched]:
            cells = []
            for m in methods:
                v = sched[s].get(m)
                rel = f" ({v / ref[m]:.2f})" if v and m in ref else ""
                cells.append(f"{v:.1f}{rel}" if v else "–")
            lines.append(f"| {s} | " + " | ".join(cells) + " |")
        lines.append("")
        lines.append("In brackets: time relative to dynamic,4 (the default).")
    a.out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
