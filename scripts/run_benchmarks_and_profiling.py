"""
Phase 6 (Task 4): Run systematic CPU/GPU benchmarks across batch sizes, dump CUDA
occupancy metrics, capture Nsight Systems profiles (nsys), and extract structured
CSV summaries from Nsight SQLite traces for plotting and REPORT.md.
"""

from __future__ import annotations

import csv
import sqlite3
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD_DIR = ROOT / "build"
CPU_EXE = BUILD_DIR / "lenet5_cpu.exe"
CUDA_EXE = BUILD_DIR / "cnn_cuda.exe"
NSYS_EXE = Path(
    r"C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.3.2\target-windows-x64\nsys.exe"
)

BENCH_DIR = ROOT / "results" / "benchmarks"
NSIGHT_DIR = ROOT / "results" / "nsight"
NSIGHT_RAW_DIR = NSIGHT_DIR / "raw"


def run_cmd(cmd: list[str], capture_to: Path | None = None) -> str:
    print(f"\n$ {' '.join(cmd)}")
    proc = subprocess.run(
        cmd,
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    output = proc.stdout or ""
    if capture_to is not None:
        capture_to.parent.mkdir(parents=True, exist_ok=True)
        capture_to.write_text(output, encoding="utf-8")
    if proc.returncode != 0:
        print(output)
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {' '.join(cmd)}")
    # Print concise tail
    lines = [ln for ln in output.strip().splitlines() if ln.strip()]
    for ln in lines[-12:]:
        print("  " + ln)
    return output


def copy_kind_label(copy_kind: int) -> str:
    # CUPTI_ACTIVITY_MEMCPY_KIND: 1=HtoD, 2=DtoH, 3=HtoA, 4=AtoH, 5=AtoA, 6=AtoD, 7=DtoA, 8=DtoD, 9=HtoH, 10=PtoP
    return {1: "H2D", 2: "D2H", 8: "D2D"}.get(copy_kind, f"KIND_{copy_kind}")


def mem_kind_label(mem_kind: int) -> str:
    # From ENUM_CUDA_MEM_KIND in Nsight Systems SQLite:
    # 0=Pageable, 1=Pinned, 2=Device, 3=Array, 4=Managed
    return {0: "Pageable", 1: "Pinned", 2: "Device", 3: "Array", 4: "Managed"}.get(
        mem_kind, f"Mem_{mem_kind}"
    )


def compute_union_duration_ns(intervals: list[tuple[int, int]]) -> int:
    if not intervals:
        return 0
    sorted_iv = sorted(intervals)
    total = 0
    cur_s, cur_e = sorted_iv[0]
    for s, e in sorted_iv[1:]:
        if s <= cur_e:
            if e > cur_e:
                cur_e = e
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    total += cur_e - cur_s
    return total


def compute_intersection_ns(a: list[tuple[int, int]], b: list[tuple[int, int]]) -> int:
    if not a or not b:
        return 0
    def merge(iv: list[tuple[int, int]]) -> list[tuple[int, int]]:
        iv = sorted(iv)
        out = [iv[0]]
        for s, e in iv[1:]:
            if s <= out[-1][1]:
                out[-1] = (out[-1][0], max(out[-1][1], e))
            else:
                out.append((s, e))
        return out

    ma = merge(a)
    mb = merge(b)
    i = j = 0
    overlap = 0
    while i < len(ma) and j < len(mb):
        lo = max(ma[i][0], mb[j][0])
        hi = min(ma[i][1], mb[j][1])
        if hi > lo:
            overlap += hi - lo
        if ma[i][1] < mb[j][1]:
            i += 1
        else:
            j += 1
    return overlap


def extract_nsys_sqlite(tag: str, sqlite_path: Path):
    con = sqlite3.connect(str(sqlite_path))
    cur = con.cursor()

    tables = {r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    str_map = dict(cur.execute("SELECT id, value FROM StringIds").fetchall())

    kernel_rows = []
    kernel_intervals: list[tuple[int, int]] = []
    if "CUPTI_ACTIVITY_KIND_KERNEL" in tables:
        q = cur.execute(
            """
            SELECT start, end, streamId, shortName, demangledName,
                   gridX, gridY, gridZ, blockX, blockY, blockZ,
                   registersPerThread, staticSharedMemory, dynamicSharedMemory
            FROM CUPTI_ACTIVITY_KIND_KERNEL
            ORDER BY start ASC
            """
        ).fetchall()

        agg = defaultdict(list)
        for row in q:
            start, end, stream_id, short_id, dem_id, gx, gy, gz, bx, by, bz, regs, ssmem, dsmem = row
            dur_ns = end - start
            kernel_intervals.append((start, end))
            short_name = str_map.get(short_id, f"id_{short_id}")
            dem_name = str_map.get(dem_id, short_name)
            agg[(short_name, dem_name, bx, by, bz, regs, ssmem, dsmem)].append((dur_ns, gx, gy, gz))

        total_kern_ns = sum(end - start for start, end in kernel_intervals)
        for (short_name, dem_name, bx, by, bz, regs, ssmem, dsmem), items in agg.items():
            durs = [x[0] for x in items]
            tot_ns = sum(durs)
            avg_us = (tot_ns / len(durs)) / 1000.0
            gx, gy, gz = items[0][1], items[0][2], items[0][3]
            kernel_rows.append({
                "tag": tag,
                "short_name": short_name,
                "demangled_name": dem_name,
                "instances": len(durs),
                "total_us": tot_ns / 1000.0,
                "avg_us": avg_us,
                "min_us": min(durs) / 1000.0,
                "max_us": max(durs) / 1000.0,
                "pct_gpu_kernel_time": (100.0 * tot_ns / total_kern_ns) if total_kern_ns > 0 else 0.0,
                "grid": f"({gx},{gy},{gz})",
                "block": f"({bx},{by},{bz})",
                "regs_per_thread": regs,
                "static_smem_bytes": ssmem,
                "dynamic_smem_bytes": dsmem,
            })

    memcpy_rows = []
    memcpy_intervals: list[tuple[int, int]] = []
    if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
        mq = cur.execute(
            """
            SELECT start, end, streamId, copyKind, srcKind, dstKind, bytes
            FROM CUPTI_ACTIVITY_KIND_MEMCPY
            ORDER BY start ASC
            """
        ).fetchall()

        m_agg = defaultdict(list)
        # Group inference transfers separately from tiny weight uploads by checking payload size
        # (LeNet-5 B=256 H2D batch = 200,704 B; VGG-11 B=64 H2D batch = 786,432 B)
        for start, end, stream_id, ckind, skind, dkind, nbytes in mq:
            dur_ns = end - start
            memcpy_intervals.append((start, end))
            direction = copy_kind_label(ckind)
            host_kind = mem_kind_label(skind if direction == "H2D" else dkind)
            phase = "batch" if (direction == "D2H" or nbytes >= 700_000 or (tag.startswith("lenet5") and nbytes >= 150_000)) else "weights"
            m_agg[(direction, host_kind, phase)].append((dur_ns, nbytes))

        for (direction, host_kind, phase), items in m_agg.items():
            durs = [x[0] for x in items]
            tot_bytes = sum(x[1] for x in items)
            tot_ns = sum(durs)
            gbps = (tot_bytes / tot_ns) if tot_ns > 0 else 0.0  # bytes/ns == GB/s (1e9 B/s)
            memcpy_rows.append({
                "tag": tag,
                "direction": direction,
                "phase": phase,
                "host_mem_kind": host_kind,
                "calls": len(items),
                "total_bytes": tot_bytes,
                "total_us": tot_ns / 1000.0,
                "avg_us": (tot_ns / len(items)) / 1000.0,
                "effective_GBps": gbps,
            })

    # Stream overlap summary (skip initial tiny weight-upload H2Ds before inference loop by focusing on full trace
    # and also computing steady-state per-inference overlap)
    k_union_ns = compute_union_duration_ns(kernel_intervals)
    m_union_ns = compute_union_duration_ns(memcpy_intervals)
    km_overlap_ns = compute_intersection_ns(kernel_intervals, memcpy_intervals)
    all_iv = kernel_intervals + memcpy_intervals
    gpu_busy_union_ns = compute_union_duration_ns(all_iv)

    # Extract a 4-batch timeline window near the middle of the inference run for visualization
    timeline_events = []
    if tag in ("vgg11_opt_tuned", "vgg11_opt_full") and "CUPTI_ACTIVITY_KIND_KERNEL" in tables:
        k_all = cur.execute(
            "SELECT start, end, streamId, shortName FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start ASC"
        ).fetchall()
        m_all = []
        if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
            m_all = cur.execute(
                "SELECT start, end, streamId, copyKind, bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY ORDER BY start ASC"
            ).fetchall()

        # Filter strictly to inference batch H2D transfers (786,432 bytes = 64 * 3 * 32 * 32 * 4)
        batch_h2d = [r for r in m_all if r[3] == 1 and r[4] == 786_432]
        if len(batch_h2d) >= 7:
            w_start = batch_h2d[4][0]
            w_end = batch_h2d[7][0]
            for s, e, sid, ckind, nbytes in m_all:
                if s >= w_start and e <= w_end:
                    timeline_events.append({
                        "tag": tag,
                        "stream_id": sid,
                        "kind": copy_kind_label(ckind),
                        "label": copy_kind_label(ckind),
                        "rel_start_us": (s - w_start) / 1000.0,
                        "rel_end_us": (e - w_start) / 1000.0,
                    })
            for s, e, sid, short_id in k_all:
                if s >= w_start and e <= w_end:
                    sname = str_map.get(short_id, "kernel")
                    timeline_events.append({
                        "tag": tag,
                        "stream_id": sid,
                        "kind": "KERNEL",
                        "label": sname,
                        "rel_start_us": (s - w_start) / 1000.0,
                        "rel_end_us": (e - w_start) / 1000.0,
                    })

    overlap_row = {
        "tag": tag,
        "kernel_union_us": k_union_ns / 1000.0,
        "memcpy_union_us": m_union_ns / 1000.0,
        "kernel_memcpy_overlap_us": km_overlap_ns / 1000.0,
        "gpu_busy_union_us": gpu_busy_union_ns / 1000.0,
        "overlap_pct_of_memcpy": (100.0 * km_overlap_ns / m_union_ns) if m_union_ns > 0 else 0.0,
    }

    con.close()
    return kernel_rows, memcpy_rows, overlap_row, timeline_events


def extract_all_nsight_sqlite() -> None:
    tags = [
        "lenet5_baseline",
        "lenet5_opt_full",
        "vgg11_baseline",
        "vgg11_opt_tiled",
        "vgg11_opt_tuned",
        "vgg11_opt_full",
    ]
    all_kernels = []
    all_memcpy = []
    all_overlap = []
    all_timeline = []

    for tag in tags:
        sqlite_path = (NSIGHT_RAW_DIR / tag).with_suffix(".sqlite")
        if not sqlite_path.exists():
            raise RuntimeError(f"Expected SQLite trace missing: {sqlite_path}")
        k_rows, m_rows, ov_row, tl_events = extract_nsys_sqlite(tag, sqlite_path)
        all_kernels.extend(k_rows)
        all_memcpy.extend(m_rows)
        all_overlap.append(ov_row)
        all_timeline.extend(tl_events)

    def write_dict_csv(path: Path, rows: list[dict]):
        if not rows:
            return
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {len(rows)} rows -> {path}")

    write_dict_csv(NSIGHT_DIR / "nsys_kernel_summary.csv", all_kernels)
    write_dict_csv(NSIGHT_DIR / "nsys_memcpy_summary.csv", all_memcpy)
    write_dict_csv(NSIGHT_DIR / "nsys_stream_overlap.csv", all_overlap)
    write_dict_csv(NSIGHT_DIR / "vgg11_timeline_window.csv", all_timeline)


def main() -> None:
    if "--extract-only" in sys.argv:
        extract_all_nsight_sqlite()
        return

    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    NSIGHT_DIR.mkdir(parents=True, exist_ok=True)
    NSIGHT_RAW_DIR.mkdir(parents=True, exist_ok=True)

    occ_csv = BENCH_DIR / "occupancy_metrics.csv"
    bench_csv = BENCH_DIR / "benchmark_summary.csv"
    if bench_csv.exists():
        bench_csv.unlink()

    print("=== 1. Dumping CUDA Kernel Occupancy Metrics ===")
    run_cmd([str(CUDA_EXE), "--dump-occupancy", str(occ_csv)])

    print("\n=== 2. Running CPU Reference Benchmarks ===")
    # LeNet-5 full 10,000 images (~3.3s)
    run_cmd([
        str(CPU_EXE), "--arch", "lenet5", "--batch-size", "64",
        "--num-images", "10000", "--csv", str(bench_csv)
    ])
    # Simplified VGG-11: evaluate 500 images on CPU (~15s) for CPU reference ms/img
    run_cmd([
        str(CPU_EXE), "--arch", "vgg11", "--batch-size", "64",
        "--num-images", "500", "--csv", str(bench_csv)
    ])

    print("\n=== 3. Running CUDA Benchmarks Across Architectures, Modes & Batch Sizes ===")
    # LeNet-5 full 10,000 images across B = 1, 16, 64, 256
    run_cmd([
        str(CUDA_EXE), "--arch", "lenet5", "--mode", "all",
        "--batch-size", "64", "--num-images", "10000",
        "--warmup", "2", "--repeats", "3", "--verify-cpu", "10000",
        "--csv", str(bench_csv),
    ])
    for bs in (1, 16, 256):
        run_cmd([
            str(CUDA_EXE), "--arch", "lenet5", "--mode", "all",
            "--batch-size", str(bs), "--num-images", "10000",
            "--warmup", "2", "--repeats", "3",
            "--csv", str(bench_csv),
        ])

    # Simplified VGG-11: full 10,000 images on B=64 and B=256; 1,024 images for B=1 and B=16
    run_cmd([
        str(CUDA_EXE), "--arch", "vgg11", "--mode", "all",
        "--batch-size", "64", "--num-images", "10000",
        "--warmup", "1", "--repeats", "3", "--verify-cpu", "256",
        "--csv", str(bench_csv),
    ])
    run_cmd([
        str(CUDA_EXE), "--arch", "vgg11", "--mode", "all",
        "--batch-size", "256", "--num-images", "10000",
        "--warmup", "1", "--repeats", "3",
        "--csv", str(bench_csv),
    ])
    for bs in (1, 16):
        run_cmd([
            str(CUDA_EXE), "--arch", "vgg11", "--mode", "all",
            "--batch-size", str(bs), "--num-images", "1024",
            "--warmup", "1", "--repeats", "2",
            "--csv", str(bench_csv),
        ])

    print("\n=== 4. Capturing NVIDIA Nsight Systems Profiles ===")
    nsys_profiles = [
        ("lenet5_baseline", ["--arch", "lenet5", "--mode", "baseline", "--batch-size", "256", "--num-images", "10000", "--warmup", "0", "--repeats", "1"]),
        ("lenet5_opt_full", ["--arch", "lenet5", "--mode", "opt_full", "--batch-size", "256", "--num-images", "10000", "--warmup", "0", "--repeats", "1"]),
        ("vgg11_baseline",  ["--arch", "vgg11",  "--mode", "baseline", "--batch-size", "64",  "--num-images", "1024",  "--warmup", "0", "--repeats", "1"]),
        ("vgg11_opt_tiled", ["--arch", "vgg11",  "--mode", "opt_tiled","--batch-size", "64",  "--num-images", "1024",  "--warmup", "0", "--repeats", "1"]),
        ("vgg11_opt_tuned", ["--arch", "vgg11",  "--mode", "opt_tuned","--batch-size", "64",  "--num-images", "1024",  "--warmup", "0", "--repeats", "1"]),
        ("vgg11_opt_full",  ["--arch", "vgg11",  "--mode", "opt_full", "--batch-size", "64",  "--num-images", "1024",  "--warmup", "0", "--repeats", "1"]),
    ]

    all_kernels = []
    all_memcpy = []
    all_overlap = []
    all_timeline = []

    for tag, args in nsys_profiles:
        out_prefix = NSIGHT_RAW_DIR / tag
        stats_txt = NSIGHT_DIR / f"{tag}_stats.txt"
        cmd = [
            str(NSYS_EXE), "profile",
            "--sample=none", "--trace=cuda", "--stats=true",
            "--force-overwrite=true", "-o", str(out_prefix),
            str(CUDA_EXE), *args,
        ]
        run_cmd(cmd, capture_to=stats_txt)

    extract_all_nsight_sqlite()


if __name__ == "__main__":
    main()
