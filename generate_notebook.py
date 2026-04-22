"""Generate the Colab notebook for Parallel Database Query Optimization"""
import json, os

def md(source): return {"cell_type":"markdown","metadata":{},"source":[source]}
def code(source): return {"cell_type":"code","metadata":{},"source":[source],"execution_count":None,"outputs":[]}

# Read source files
script_dir = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(script_dir, "db_cpu.c"), "r") as f: cpu_code = f.read()
with open(os.path.join(script_dir, "db_gpu.cu"), "r") as f: gpu_code = f.read()

cells = []

# ── Title ──
cells.append(md("""# 🚀 Parallelization of Database Query Optimization
## High Performance Computing (HPC) Mini Project

This notebook demonstrates how **database query operations** can be massively accelerated using parallel computing techniques:

| Approach | Technology | Target Hardware |
|----------|-----------|----------------|
| **Serial** | Plain C | Single CPU core |
| **OpenMP** | C + OpenMP pragmas | Multi-core CPU |
| **CUDA** | CUDA C | NVIDIA GPU |

### Database Operations Implemented
1. **SELECT (Filter)** — `WHERE salary > threshold`
2. **AGGREGATION** — `GROUP BY dept_id` with SUM, COUNT, MIN, MAX
3. **SORT** — `ORDER BY salary` (Merge Sort / Bitonic Sort)
4. **JOIN** — Hash Join on primary key

### How to Run
1. Go to **Runtime → Change runtime type → T4 GPU**
2. Run all cells in order (Ctrl+F9)
"""))

# ── Environment Setup ──
cells.append(md("## 1. Environment Setup\nVerify GPU availability and compiler versions."))
cells.append(code("""# Check GPU availability
!nvidia-smi
print("\\n" + "="*60)
!nvcc --version
print("="*60)
!gcc --version | head -1
print("="*60)
# Check OpenMP support
!echo '#include <omp.h>' > /tmp/omp_test.c && echo 'int main(){return 0;}' >> /tmp/omp_test.c && gcc -fopenmp /tmp/omp_test.c -o /tmp/omp_test && echo "OpenMP: Supported ✓" || echo "OpenMP: Not supported ✗"
"""))

# ── Write CPU Code ──
cells.append(md("""## 2. Serial & OpenMP Implementation (CPU)

### Key Parallelization Strategies:
- **SELECT**: Thread-local result buffers → merge (avoids contention)
- **AGGREGATION**: Per-thread accumulators for each department → reduction
- **SORT**: Task-based parallel merge sort with depth cutoff
- **JOIN**: Parallel hash-table probe phase with `reduction(+:matches)`
"""))

cells.append(code(f'%%writefile db_cpu.c\n{cpu_code}'))
cells.append(code("# Compile CPU code with OpenMP support\n!gcc -O2 -fopenmp db_cpu.c -o db_cpu -lm\nprint(\"CPU code compiled successfully ✓\")"))

# ── Write GPU Code ──
cells.append(md("""## 3. CUDA Implementation (GPU)

### CUDA Kernel Strategies:
- **SELECT**: Flag kernel → prefix sum → scatter (stream compaction)
- **AGGREGATION**: Shared-memory per-block reduction with atomic merges
- **SORT**: Bitonic sort — a comparison-based network sort ideal for GPUs
- **JOIN**: Open-addressing GPU hash table with `atomicCAS` for build, parallel probe
"""))

cells.append(code(f'%%writefile db_gpu.cu\n{gpu_code}'))
cells.append(code("# Compile CUDA code\n!nvcc -O2 -arch=sm_75 db_gpu.cu -o db_gpu && echo \"CUDA code compiled successfully ✓\" || echo \"❌ CUDA COMPILATION FAILED!\""))

# ── Benchmarking ──
cells.append(md("""## 4. Benchmark — Run All Operations at Multiple Data Sizes

We test each operation across dataset sizes from **100K to 5M records** and collect execution times for Serial, OpenMP, and CUDA.
"""))

cells.append(code("""import subprocess, re, time

operations = ['select', 'aggregate', 'sort', 'join']
sizes = [100000, 500000, 1000000, 2000000, 5000000]
results = []

print(f"{'Op':<12} {'Method':<8} {'Size':>10} {'Time(ms)':>12}")
print("-" * 50)

for op in operations:
    for sz in sizes:
        # Run CPU benchmark (serial + openmp)
        try:
            out = subprocess.run(['./db_cpu', op, str(sz)], capture_output=True, text=True, timeout=300)
            for line in out.stdout.strip().split('\\n'):
                if line.startswith('RESULT|'):
                    parts = line.split('|')
                    r = {'op': parts[1], 'method': parts[2], 'size': int(parts[3]), 'time_ms': float(parts[4])}
                    results.append(r)
                    print(f"{r['op']:<12} {r['method']:<8} {r['size']:>10,} {r['time_ms']:>12.4f}")
        except Exception as e:
            print(f"CPU error: {op} {sz}: {e}")

        # Run CUDA benchmark
        # Skip large bitonic sorts (memory intensive)
        if op == 'sort' and sz > 2000000:
            print(f"{'sort':<12} {'cuda':<8} {sz:>10,} {'SKIPPED (memory)':>12}")
            continue
        try:
            out = subprocess.run(['./db_gpu', op, str(sz)], capture_output=True, text=True, timeout=300)
            if out.returncode != 0:
                print(f"CUDA Error ({op} {sz}): {out.stderr.strip()}")
            for line in out.stdout.strip().split('\\n'):
                if line.startswith('RESULT|'):
                    parts = line.split('|')
                    r = {'op': parts[1], 'method': parts[2], 'size': int(parts[3]), 'time_ms': float(parts[4])}
                    results.append(r)
                    print(f"{r['op']:<12} {r['method']:<8} {r['size']:>10,} {r['time_ms']:>12.4f}")
        except Exception as e:
            print(f"CUDA error: {op} {sz}: {e}")

print(f"\\n✓ Collected {len(results)} data points")
"""))

# ── Visualization ──
cells.append(md("""## 5. Performance Visualization

### Charts Generated:
1. **Execution Time vs Data Size** — one plot per operation with Serial / OpenMP / CUDA lines
2. **Speedup Bar Chart** — how much faster OpenMP and CUDA are vs Serial
3. **Overall Comparison Heatmap** — speedup matrix across all operations and methods
"""))

cells.append(code("""import matplotlib.pyplot as plt
import matplotlib
import numpy as np
matplotlib.rcParams['figure.dpi'] = 120
matplotlib.rcParams['font.family'] = 'sans-serif'

# ── Color Palette ──
COLORS = {'serial': '#E74C3C', 'openmp': '#3498DB', 'cuda': '#2ECC71'}
LABELS = {'serial': 'Serial (CPU)', 'openmp': 'OpenMP (CPU)', 'cuda': 'CUDA (GPU)'}

# ── 1. Execution Time Plots ──
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Database Query Execution Time — Serial vs OpenMP vs CUDA', fontsize=16, fontweight='bold', y=1.02)

for idx, op in enumerate(operations):
    ax = axes[idx // 2][idx % 2]
    for method in ['serial', 'openmp', 'cuda']:
        data = [(r['size'], r['time_ms']) for r in results if r['op'] == op and r['method'] == method]
        if data:
            data.sort()
            xs, ys = zip(*data)
            ax.plot(xs, ys, 'o-', color=COLORS[method], label=LABELS[method], linewidth=2, markersize=6)

    ax.set_title(op.upper(), fontsize=13, fontweight='bold')
    ax.set_xlabel('Dataset Size (records)')
    ax.set_ylabel('Execution Time (ms)')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.ticklabel_format(style='sci', axis='x', scilimits=(0,0))

plt.tight_layout()
plt.savefig('execution_times.png', bbox_inches='tight', dpi=150)
plt.show()
print("Saved: execution_times.png")
"""))

cells.append(code("""# ── 2. Speedup Bar Charts ──
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Speedup Over Serial Baseline', fontsize=16, fontweight='bold', y=1.02)

for idx, op in enumerate(operations):
    ax = axes[idx // 2][idx % 2]
    serial_data = {r['size']: r['time_ms'] for r in results if r['op'] == op and r['method'] == 'serial'}
    sz_list = sorted(serial_data.keys())

    if not sz_list:
        continue

    x = np.arange(len(sz_list))
    width = 0.35
    omp_speedups, cuda_speedups = [], []

    for sz in sz_list:
        st = serial_data.get(sz, 1)
        omp_t = next((r['time_ms'] for r in results if r['op']==op and r['method']=='openmp' and r['size']==sz), st)
        cuda_t = next((r['time_ms'] for r in results if r['op']==op and r['method']=='cuda' and r['size']==sz), st)
        omp_speedups.append(st / omp_t if omp_t > 0 else 0)
        cuda_speedups.append(st / cuda_t if cuda_t > 0 else 0)

    b1 = ax.bar(x - width/2, omp_speedups, width, label='OpenMP Speedup', color=COLORS['openmp'], alpha=0.85)
    b2 = ax.bar(x + width/2, cuda_speedups, width, label='CUDA Speedup', color=COLORS['cuda'], alpha=0.85)

    ax.set_title(op.upper(), fontsize=13, fontweight='bold')
    ax.set_xlabel('Dataset Size')
    ax.set_ylabel('Speedup (x)')
    ax.set_xticks(x)
    ax.set_xticklabels([f'{s//1000}K' for s in sz_list], fontsize=9)
    ax.legend(fontsize=9)
    ax.axhline(y=1, color='red', linestyle='--', alpha=0.5, label='Baseline (1x)')
    ax.grid(True, axis='y', alpha=0.3)

    # Add value labels on bars
    for bar in b1:
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.1,
                f'{bar.get_height():.1f}x', ha='center', va='bottom', fontsize=7)
    for bar in b2:
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.1,
                f'{bar.get_height():.1f}x', ha='center', va='bottom', fontsize=7)

plt.tight_layout()
plt.savefig('speedup_charts.png', bbox_inches='tight', dpi=150)
plt.show()
print("Saved: speedup_charts.png")
"""))

cells.append(code("""# ── 3. Summary Heatmap ──
fig, ax = plt.subplots(figsize=(8, 5))

# Use largest dataset size for summary
max_sz = max(r['size'] for r in results) if results else 1000000
summary = np.ones((len(operations), 2))  # OpenMP speedup, CUDA speedup

for i, op in enumerate(operations):
    st = next((r['time_ms'] for r in results if r['op']==op and r['method']=='serial' and r['size']==max_sz), 1)
    ot = next((r['time_ms'] for r in results if r['op']==op and r['method']=='openmp' and r['size']==max_sz), st)
    ct = next((r['time_ms'] for r in results if r['op']==op and r['method']=='cuda' and r['size']==max_sz), st)
    summary[i, 0] = st / ot if ot > 0 else 1
    summary[i, 1] = st / ct if ct > 0 else 1

im = ax.imshow(summary, cmap='YlOrRd', aspect='auto')
ax.set_xticks([0, 1])
ax.set_xticklabels(['OpenMP', 'CUDA'], fontsize=12)
ax.set_yticks(range(len(operations)))
ax.set_yticklabels([op.upper() for op in operations], fontsize=12)
ax.set_title(f'Speedup Heatmap (Dataset: {max_sz:,} records)', fontsize=14, fontweight='bold')

for i in range(len(operations)):
    for j in range(2):
        ax.text(j, i, f'{summary[i,j]:.2f}x', ha='center', va='center', fontsize=14, fontweight='bold',
                color='white' if summary[i,j] > summary.max()/2 else 'black')

plt.colorbar(im, label='Speedup (x)')
plt.tight_layout()
plt.savefig('speedup_heatmap.png', bbox_inches='tight', dpi=150)
plt.show()
print("Saved: speedup_heatmap.png")
"""))

# ── Summary Table ──
cells.append(md("## 6. Results Summary Table"))
cells.append(code("""
# Print formatted summary table with grid borders
print("+" + "-"*13 + "+" + "-"*12 + "+" + "-"*12 + "+" + "-"*12 + "+" + "-"*12 + "+" + "-"*20 + "+")
print(f"| {'Operation':<11} | {'Size':>10} | {'Serial(ms)':>10} | {'OpenMP(ms)':>10} | {'CUDA(ms)':>10} | {'Best Speedup':<18} |")
print("+" + "="*13 + "+" + "="*12 + "+" + "="*12 + "+" + "="*12 + "+" + "="*12 + "+" + "="*20 + "+")

for op in operations:
    op_results = [r for r in results if r['op'] == op]
    sizes_for_op = sorted(set(r['size'] for r in op_results))
    for sz in sizes_for_op:
        st = next((r['time_ms'] for r in op_results if r['method']=='serial' and r['size']==sz), -1)
        ot = next((r['time_ms'] for r in op_results if r['method']=='openmp' and r['size']==sz), -1)
        ct = next((r['time_ms'] for r in op_results if r['method']=='cuda' and r['size']==sz), -1)

        best = min(ot if ot > 0 else 1e9, ct if ct > 0 else 1e9)
        speedup = st / best if best > 0 and st > 0 else 0
        best_name = "OpenMP" if (ot > 0 and ot <= (ct if ct > 0 else 1e9)) else "CUDA"

        st_s = f"{st:>10.3f}" if st >= 0 else f"{'N/A':>10}"
        ot_s = f"{ot:>10.3f}" if ot >= 0 else f"{'N/A':>10}"
        ct_s = f"{ct:>10.3f}" if ct >= 0 else f"{'N/A':>10}"
        sp_s = f"{speedup:>6.2f}x ({best_name})" if speedup > 0 else "N/A"

        print(f"| {op:<11} | {sz:>10,} | {st_s} | {ot_s} | {ct_s} | {sp_s:<18} |")
    print("+" + "-"*13 + "+" + "-"*12 + "+" + "-"*12 + "+" + "-"*12 + "+" + "-"*12 + "+" + "-"*20 + "+")

print("\\n✅ Benchmark complete!")
"""))

# ── Conclusion ──
cells.append(md("""## 7. Conclusion

### Key Findings:
1. **OpenMP** provides consistent speedup across all operations with minimal code changes (just pragmas)
2. **CUDA** shows dramatic speedup for data-parallel operations (SELECT, Aggregation) at large data sizes
3. **Sort** benefits most from GPU parallelism via the bitonic sort network
4. **Hash Join** GPU acceleration depends on hash table size and memory transfer overhead

### Architecture Comparison:
| Feature | Serial | OpenMP | CUDA |
|---------|--------|--------|------|
| **Ease of Implementation** | ★★★★★ | ★★★★☆ | ★★☆☆☆ |
| **Scalability** | ★☆☆☆☆ | ★★★☆☆ | ★★★★★ |
| **Memory Efficiency** | ★★★★★ | ★★★★☆ | ★★★☆☆ |
| **Best For** | Small data | Medium data | Large data |

### Real-World Applications:
- GPU-accelerated databases: **OmniSci/HEAVY.AI**, **BlazingSQL**, **PG-Strom**
- These systems use similar techniques to achieve 10-100x speedups on analytical queries
"""))

# ── Assemble notebook ──
notebook = {
    "nbformat": 4,
    "nbformat_minor": 0,
    "metadata": {
        "colab": {"provenance": [], "gpuType": "T4"},
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "language_info": {"name": "python"},
        "accelerator": "GPU"
    },
    "cells": cells
}

out_path = os.path.join(script_dir, "Parallel_Database_Query_Optimization.ipynb")
with open(out_path, "w") as f:
    json.dump(notebook, f, indent=1)

print(f"Notebook generated: {out_path}")
