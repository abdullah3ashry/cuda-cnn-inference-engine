"""
Phase 6 (Task 4): Generate 5 high-resolution (300 DPI) publication-quality plots
from benchmark_summary.csv, occupancy_metrics.csv, and Nsight Systems SQLite extracts.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT / "results" / "benchmarks"
NSIGHT_DIR = ROOT / "results" / "nsight"
PLOTS_DIR = ROOT / "results" / "plots"

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

MODE_LABELS = {
    "cpu": "CPU Reference",
    "baseline": "GPU Baseline",
    "opt_tiled": "Opt 1: Tiled",
    "opt_tuned": "Opt 2: Tuned+Fused",
    "opt_full": "Opt 3: Full Async",
}
MODE_COLORS = {
    "cpu": "#64748b",
    "baseline": "#ef4444",
    "opt_tiled": "#f59e0b",
    "opt_tuned": "#3b82f6",
    "opt_full": "#10b981",
}


def read_csv_dicts(path: Path) -> list[dict[str, str]]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_fig1_speedup(bench_rows: list[dict[str, str]]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))
    configs = [("lenet5", 256, "LeNet-5 (MNIST, B=256)"), ("vgg11", 64, "Simplified VGG-11 (CIFAR-10, B=64)")]
    modes = ["baseline", "opt_tiled", "opt_tuned", "opt_full"]

    for ax, (arch, bs, title) in zip(axes, configs):
        sub = {
            r["mode"]: r
            for r in bench_rows
            if r["arch"] == arch and int(r["batch_size"]) == bs
        }
        cpu_rows = [r for r in bench_rows if r["arch"] == arch and r["mode"] == "cpu"]
        cpu_ms_per_img = float(cpu_rows[0]["ms_per_img_e2e"]) if cpu_rows else None

        x = np.arange(len(modes))
        w = 0.38
        kern_vals = [float(sub[m]["kernel_only_ms"]) / float(sub[m]["num_images"]) for m in modes]
        e2e_vals = [float(sub[m]["ms_per_img_e2e"]) for m in modes]
        base_e2e = e2e_vals[0]

        bars1 = ax.bar(x - w / 2, kern_vals, w, label="Kernel-Only (ms/img)", color="#1d4ed8", alpha=0.88)
        bars2 = ax.bar(x + w / 2, e2e_vals, w, label="End-to-End w/ Transfers (ms/img)", color="#059669", alpha=0.88)

        for i, b in enumerate(bars2):
            sp_vs_base = base_e2e / e2e_vals[i]
            sp_vs_cpu = (cpu_ms_per_img / e2e_vals[i]) if cpu_ms_per_img else 0.0
            lbl = f"{e2e_vals[i]:.4f}\n({sp_vs_base:.2f}x"
            if cpu_ms_per_img:
                lbl += f"\n{sp_vs_cpu:.0f}x CPU)"
            else:
                lbl += ")"
            ax.text(
                b.get_x() + b.get_width() * 0.56,
                b.get_height() + 0.025 * max(e2e_vals),
                lbl,
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
            )
        for b, kv in zip(bars1, kern_vals):
            ax.text(
                b.get_x() + b.get_width() * 0.44,
                b.get_height() + 0.015 * max(e2e_vals),
                f"{kv:.4f}",
                ha="center",
                va="bottom",
                fontsize=7.4,
                color="#1e3a8a",
            )

        ax.set_xticks(x)
        ax.set_xticklabels([MODE_LABELS[m] for m in modes], rotation=12, ha="right")
        ax.set_ylabel("Latency per Image (ms / image)")
        ax.set_title(title + (f"\n(CPU ref: {cpu_ms_per_img:.4f} ms/img)" if cpu_ms_per_img else ""))
        ax.set_ylim(0, max(e2e_vals) * 1.32)
        ax.legend(loc="upper right", fontsize=8.5)

    fig.suptitle("Optimization Progression: Kernel-Only vs End-to-End Per-Image Latency", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "fig1_optimization_speedup.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig2_batch_scaling(bench_rows: list[dict[str, str]]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    batches = [1, 16, 64, 256]
    modes = ["baseline", "opt_tiled", "opt_tuned", "opt_full"]

    for ax, (arch, title) in zip(axes, [("lenet5", "LeNet-5 (MNIST) Throughput Scaling"), ("vgg11", "Simplified VGG-11 (CIFAR-10) Throughput Scaling")]):
        for m in modes:
            pts = []
            for b in batches:
                match = [r for r in bench_rows if r["arch"] == arch and r["mode"] == m and int(r["batch_size"]) == b]
                pts.append(float(match[0]["throughput_img_per_s"]) if match else 0.0)
            ax.plot(
                batches, pts, marker="o", linewidth=2.2, markersize=6,
                color=MODE_COLORS[m], label=f"{MODE_LABELS[m]} ({pts[-1]:,.0f} img/s @ B=256)"
            )

        cpu_rows = [r for r in bench_rows if r["arch"] == arch and r["mode"] == "cpu"]
        if cpu_rows:
            cpu_tp = float(cpu_rows[0]["throughput_img_per_s"])
            ax.axhline(cpu_tp, linestyle="--", color=MODE_COLORS["cpu"], linewidth=1.6, label=f"CPU Ref ({cpu_tp:,.0f} img/s)")

        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(batches)
        ax.set_xticklabels([str(b) for b in batches])
        ax.set_xlim(0.85, 310)
        ax.set_xlabel("Batch Size (B)")
        ax.set_ylabel("End-to-End Throughput (images / sec, log scale)")
        ax.set_title(title)
        ax.legend(loc="lower right", fontsize=8.5)

    fig.suptitle("Batch-Size Scaling Across CUDA Optimization Levels (RTX 5050 Laptop GPU)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "fig2_batch_size_scaling.png", bbox_inches="tight")
    plt.close(fig)


def categorize_kernel(short_name: str) -> str:
    s = short_name.lower()
    if "conv2d" in s:
        return "Conv2D"
    if "linear" in s:
        return "Linear (FC)"
    if "maxpool" in s:
        return "MaxPool2D"
    if "relu" in s:
        return "ReLU (standalone)"
    if "argmax" in s:
        return "ArgMax"
    return "Other"


def plot_fig3_kernel_breakdown(kern_rows: list[dict[str, str]]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0), gridspec_kw={"width_ratios": [1.35, 1.0]})
    categories = ["Conv2D", "Linear (FC)", "MaxPool2D", "ReLU (standalone)", "ArgMax"]
    cat_colors = {
        "Conv2D": "#2563eb",
        "Linear (FC)": "#f59e0b",
        "MaxPool2D": "#10b981",
        "ReLU (standalone)": "#ef4444",
        "ArgMax": "#8b5cf6",
    }

    panels = [
        (axes[0], ["vgg11_baseline", "vgg11_opt_tiled", "vgg11_opt_tuned", "vgg11_opt_full"],
         ["Baseline", "Opt 1: Tiled", "Opt 2: Tuned+Fused", "Opt 3: Full Async"],
         "Simplified VGG-11 (2,048 imgs, B=64)"),
        (axes[1], ["lenet5_baseline", "lenet5_opt_full"],
         ["Baseline", "Opt 3: Full Async"],
         "LeNet-5 (10,000 imgs, B=256)"),
    ]

    for ax, tags, labels, title in panels:
        x = np.arange(len(tags))
        bottoms = np.zeros(len(tags))
        totals = []
        for cat in categories:
            vals = []
            for t in tags:
                tot_ms = sum(
                    float(r["total_us"]) / 1000.0
                    for r in kern_rows
                    if r["tag"] == t and categorize_kernel(r["short_name"]) == cat
                )
                vals.append(tot_ms)
            vals_arr = np.array(vals)
            ax.bar(x, vals_arr, 0.55, bottom=bottoms, label=cat, color=cat_colors[cat], alpha=0.9)
            bottoms += vals_arr
        totals = bottoms
        for i, tot in enumerate(totals):
            ax.text(x[i], tot + 0.02 * max(totals), f"{tot:.2f} ms", ha="center", va="bottom", fontsize=9, fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel("Total GPU Kernel Time from Nsight Systems (ms)")
        ax.set_title(title)
        ax.set_ylim(0, max(totals) * 1.32)
        ax.legend(loc="upper right", ncol=2, fontsize=8.0)

    fig.suptitle("Nsight Systems Per-Kernel GPU Time Breakdown (CUPTI Kernel Activity)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "fig3_nsight_kernel_breakdown.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig4_memory_and_overlap(memcpy_rows: list[dict[str, str]], timeline_rows: list[dict[str, str]]) -> None:
    fig = plt.figure(figsize=(13.0, 7.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.35], hspace=0.38, wspace=0.25)
    ax_bw = fig.add_subplot(gs[0, 0])
    ax_bytes = fig.add_subplot(gs[0, 1])
    ax_tl = fig.add_subplot(gs[1, :])

    # Top-left: H2D & D2H Batch Transfer Bandwidth (Pageable vs Pinned on VGG-11 B=64 N=1024)
    tuned_h2d = [r for r in memcpy_rows if r["tag"] == "vgg11_opt_tuned" and r["direction"] == "H2D" and r["phase"] == "batch"]
    full_h2d = [r for r in memcpy_rows if r["tag"] == "vgg11_opt_full" and r["direction"] == "H2D" and r["phase"] == "batch"]
    tuned_d2h = [r for r in memcpy_rows if r["tag"] == "vgg11_opt_tuned" and r["direction"] == "D2H" and r["phase"] == "batch"]
    full_d2h = [r for r in memcpy_rows if r["tag"] == "vgg11_opt_full" and r["direction"] == "D2H" and r["phase"] == "batch"]

    bw_labels = ["H2D\n(Pageable)", "H2D\n(Pinned)", "D2H\n(Pageable)", "D2H\n(Pinned)"]
    bw_vals = [
        float(tuned_h2d[0]["effective_GBps"]) if tuned_h2d else 0.0,
        float(full_h2d[0]["effective_GBps"]) if full_h2d else 0.0,
        float(tuned_d2h[0]["effective_GBps"]) if tuned_d2h else 0.0,
        float(full_d2h[0]["effective_GBps"]) if full_d2h else 0.0,
    ]
    bars = ax_bw.bar(bw_labels, bw_vals, color=["#f59e0b", "#10b981", "#f59e0b", "#10b981"], width=0.52)
    for b, v in zip(bars, bw_vals):
        ax_bw.text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.2f} GB/s", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax_bw.set_ylabel("Effective Bandwidth (GB/s)")
    ax_bw.set_title("Nsight Systems Batch PCIe Bandwidth (VGG-11, B=64)")
    ax_bw.set_ylim(0, max(bw_vals) * 1.25)

    # Top-right: D2H Payload Reduction (LeNet-5 N=10000 & VGG-11 N=1024)
    d2h_pairs = [
        ("LeNet-5\n(10k imgs)", "lenet5_baseline", "lenet5_opt_full"),
        ("VGG-11\n(1,024 imgs)", "vgg11_baseline", "vgg11_opt_full"),
    ]
    x = np.arange(len(d2h_pairs))
    base_kb = [sum(int(r["total_bytes"]) for r in memcpy_rows if r["tag"] == b and r["direction"] == "D2H") / 1024.0 for _, b, _ in d2h_pairs]
    opt_kb = [sum(int(r["total_bytes"]) for r in memcpy_rows if r["tag"] == o and r["direction"] == "D2H") / 1024.0 for _, _, o in d2h_pairs]
    b1 = ax_bytes.bar(x - 0.18, base_kb, 0.34, label="Baseline (Logits + Preds: 44 B/img)", color="#ef4444")
    b2 = ax_bytes.bar(x + 0.18, opt_kb, 0.34, label="Opt 3 (Preds Only: 4 B/img)", color="#10b981")
    for b, v in zip(b1, base_kb):
        ax_bytes.text(b.get_x() + b.get_width() / 2, v + 8, f"{v:.1f} KiB", ha="center", va="bottom", fontsize=8.5)
    for b, v in zip(b2, opt_kb):
        ax_bytes.text(b.get_x() + b.get_width() / 2, v + 8, f"{v:.1f} KiB\n(11x less)", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax_bytes.set_xticks(x)
    ax_bytes.set_xticklabels([p[0] for p in d2h_pairs])
    ax_bytes.set_ylabel("Device-to-Host Transfer Volume (KiB)")
    ax_bytes.set_title("D2H Payload Reduction (Logits Kept on GPU)")
    ax_bytes.set_ylim(0, max(base_kb) * 1.25)
    ax_bytes.legend(loc="upper right", fontsize=8.5)

    # Bottom: Real Nsight Systems Timeline Window (4 batches)
    # Assign lanes:
    #   Lane 2: Opt 2 (Default Stream - Serialized)
    #   Lane 1: Opt 3 Stream A (Ping)
    #   Lane 0: Opt 3 Stream B (Pong)
    tuned_events = [r for r in timeline_rows if r["tag"] == "vgg11_opt_tuned"]
    full_events = [r for r in timeline_rows if r["tag"] == "vgg11_opt_full"]
    full_streams = sorted({int(r["stream_id"]) for r in full_events})
    s_map = {}
    if len(full_streams) >= 2:
        s_map[full_streams[0]] = 1.0
        s_map[full_streams[1]] = 0.0
    elif full_streams:
        s_map[full_streams[0]] = 1.0

    def draw_events(events, lane_fn):
        for r in events:
            s = float(r["rel_start_us"])
            e = float(r["rel_end_us"])
            w = max(e - s, 1.5)
            kind = r["kind"]
            color = "#2563eb" if kind == "KERNEL" else ("#f59e0b" if kind == "H2D" else "#10b981")
            lane = lane_fn(r)
            ax_tl.broken_barh([(s, w)], (lane - 0.32, 0.64), facecolors=color, edgecolors="none", alpha=0.92)

    draw_events(tuned_events, lambda _: 2.0)
    draw_events(full_events, lambda r: s_map.get(int(r["stream_id"]), 1.0))

    ax_tl.set_yticks([0.0, 1.0, 2.0])
    ax_tl.set_yticklabels(["Opt 3: Stream B (Async)", "Opt 3: Stream A (Async)", "Opt 2: Default Stream (Sync)"])
    ax_tl.set_xlabel("Relative Timeline Window Time (microseconds)")
    ax_tl.set_title("Actual Nsight Systems GPU Timeline (3-Batch VGG-11 Window): Sync Default Stream vs Dual-Stream Ping-Pong")
    max_t = max([float(r["rel_end_us"]) for r in (tuned_events + full_events)] + [100.0])
    ax_tl.set_xlim(-200, max_t * 1.02)
    ax_tl.set_ylim(-0.6, 2.75)

    patches = [
        mpatches.Patch(color="#f59e0b", label="H2D Memcpy"),
        mpatches.Patch(color="#2563eb", label="GPU Kernels"),
        mpatches.Patch(color="#10b981", label="D2H Memcpy"),
    ]
    ax_tl.legend(handles=patches, loc="upper right", ncol=3, fontsize=8.5)

    fig.savefig(PLOTS_DIR / "fig4_memory_bandwidth_and_stream_overlap.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig5_occupancy_and_utilization(occ_rows: list[dict[str, str]]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left: Theoretical SM Occupancy (%) for key kernels
    pick = [
        "conv2d_baseline_kernel",
        "conv2d_tiled_16x16_k3",
        "conv2d_tuned_3d_8x8x4_k3_relu",
        "conv2d_tuned_3d_4x4x16_k3_relu",
        "linear_baseline_kernel",
        "linear_tiled_16x16_kernel",
        "linear_warp_vec_kernel_relu",
        "linear_tuned_reg2x2_kernel_relu",
        "maxpool2d_tuned_1d_kernel",
    ]
    short_names = [
        "Conv2D Baseline",
        "Conv2D Tiled (16x16, K=3)",
        "Conv2D Tuned 8x8x4 (K=3)",
        "Conv2D Tuned 4x4x16 (K=3)",
        "Linear Baseline",
        "Linear Tiled (16x16)",
        "Linear Warp-Shfl (N<=8)",
        "Linear Reg2x2 (N>8)",
        "MaxPool2D Tuned 1D",
    ]
    occ_map = {r["kernel_name"]: r for r in occ_rows}
    occs = [float(occ_map[k]["theoretical_occupancy_pct"]) if k in occ_map else 0.0 for k in pick]
    regs = [int(occ_map[k]["regs_per_thread"]) if k in occ_map else 0 for k in pick]

    y = np.arange(len(pick))
    colors = ["#ef4444" if "baseline" in k else ("#f59e0b" if "tiled_16" in k else "#2563eb") for k in pick]
    bars = axes[0].barh(y, occs, color=colors, height=0.62, alpha=0.9)
    for b, o, rg in zip(bars, occs, regs):
        axes[0].text(o + 1.5, b.get_y() + b.get_height() / 2, f"{o:.1f}% ({rg} regs)", va="center", fontsize=8.3, fontweight="bold")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(short_names)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, 122)
    axes[0].set_xlabel("Theoretical SM Occupancy (%) on RTX 5050 (Max 48 Warps/SM)")
    axes[0].set_title("Per-Kernel Theoretical Occupancy & Register Usage")

    # Right: Spatial Thread Utilization across VGG-11 Stages
    stages = ["Stage 1-2\n(32x32)", "Stage 3\n(16x16)", "Stage 4\n(8x8)", "Stage 5\n(4x4)"]
    fixed_16x16 = [100.0, 100.0, 25.0, 6.25]
    tuned_3d = [100.0, 100.0, 100.0, 100.0]

    x = np.arange(len(stages))
    b1 = axes[1].bar(x - 0.18, fixed_16x16, 0.35, label="Fixed 16x16x1 Block (256 threads)", color="#ef4444", alpha=0.88)
    b2 = axes[1].bar(x + 0.18, tuned_3d, 0.35, label="Tuned 8x8x4 / 4x4x16 Block (256 threads)", color="#10b981", alpha=0.88)
    for b, v in zip(b1, fixed_16x16):
        lbl = f"{v:.0f}%" if v >= 10.0 else f"{v:.2f}%"
        axes[1].text(b.get_x() + b.get_width() / 2, v + 2, lbl, ha="center", va="bottom", fontsize=8.5)
    for b, v in zip(b2, tuned_3d):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.0f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(stages)
    axes[1].set_ylim(0, 120)
    axes[1].set_ylabel("Active Threads per 256-Thread Block (%)")
    axes[1].set_title("Eliminating Spatial Thread Waste Across VGG-11 Stages")
    axes[1].legend(loc="lower left", fontsize=8.5)

    fig.suptitle("Occupancy & Thread-Block Utilization Analysis (NVIDIA GeForce RTX 5050, sm_120)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "fig5_occupancy_and_thread_efficiency.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    bench_rows = read_csv_dicts(BENCH_DIR / "benchmark_summary.csv")
    occ_rows = read_csv_dicts(BENCH_DIR / "occupancy_metrics.csv")
    kern_rows = read_csv_dicts(NSIGHT_DIR / "nsys_kernel_summary.csv")
    memcpy_rows = read_csv_dicts(NSIGHT_DIR / "nsys_memcpy_summary.csv")
    tl_rows = read_csv_dicts(NSIGHT_DIR / "vgg11_timeline_window.csv")

    plot_fig1_speedup(bench_rows)
    plot_fig2_batch_scaling(bench_rows)
    plot_fig3_kernel_breakdown(kern_rows)
    plot_fig4_memory_and_overlap(memcpy_rows, tl_rows)
    plot_fig5_occupancy_and_utilization(occ_rows)
    print(f"Generated 5 plots in {PLOTS_DIR}")


if __name__ == "__main__":
    main()
