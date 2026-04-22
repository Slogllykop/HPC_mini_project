# Parallelization of Database Query Optimization (HPC Mini Project)

This project demonstrates the acceleration of core database query operations using parallel computing techniques. It compares three different implementation approaches: **Serial (C)**, **Multi-threaded (OpenMP)**, and **GPU-accelerated (CUDA)**.

## 🚀 Overview

The project focuses on parallelizing four fundamental relational database operations:
1.  **SELECT (Filter)**: Filtering rows based on a threshold (`WHERE salary > 100000`).
2.  **AGGREGATION (GROUP BY)**: Computing `SUM`, `COUNT`, `MIN`, and `MAX` grouped by department ID.
3.  **SORT (ORDER BY)**: Sorting records by salary using Parallel Merge Sort (CPU) and Bitonic Sort (GPU).
4.  **JOIN (Hash Join)**: Joining two tables on a primary key using a hash-based join algorithm.

## 🛠️ Technologies Used

*   **Language**: C / CUDA C
*   **Parallel APIs**: OpenMP (CPU multi-threading), CUDA (NVIDIA GPU acceleration)
*   **Analysis**: Python with Matplotlib for benchmarking and visualization
*   **Environment**: Google Colab (Target platform)

## 📂 File Structure

| File | Description |
| :--- | :--- |
| **`Parallel_Database_Query_Optimization.ipynb`** | **Main Deliverable**: The self-contained Google Colab notebook. |
| `db_cpu.c` | Source code for Serial and OpenMP (CPU) implementations. |
| `db_gpu.cu` | Source code for CUDA (GPU) implementations. |
| `generate_notebook.py` | Utility script used to package the source files into the `.ipynb` format. |

## 💻 How to Run in Google Colab

The project is designed to be executed entirely within Google Colab to leverage its free T4 GPU.

1.  **Upload**: Upload the `Parallel_Database_Query_Optimization.ipynb` file to [Google Colab](https://colab.research.google.com).
2.  **Runtime**: Change the runtime type to include a GPU:
    *   *Runtime* -> *Change runtime type* -> *Hardware accelerator* -> **T4 GPU**.
3.  **Execute**: Run all cells (*Runtime* -> *Run all* or `Ctrl+F9`).

The notebook will automatically:
*   Extract and compile the C and CUDA source files.
*   Run benchmarks across multiple dataset sizes (100K to 5M records).
*   Generate performance charts (Execution Time, Speedup Bar Charts, and a Speedup Heatmap).

## 📊 Performance Analysis

The project evaluates performance based on:
*   **Execution Time**: Comparison of wall-clock time for each operation.
*   **Speedup**: Ratio of Serial time to Parallel time (OpenMP/Serial and CUDA/Serial).
*   **Scalability**: How the speedup scales as the number of records increases.

## 📝 Conclusion

Through this project, you can observe that:
*   **OpenMP** provides easy-to-implement speedups for multi-core CPUs.
*   **CUDA** offers massive parallelism for data-intensive operations like Select and Aggregation once the data size overcomes the overhead of host-to-device memory transfer.
*   **GPU Sort** (Bitonic) is significantly faster for very large datasets compared to CPU-based sorting.

## 📊 Detailed Performance Comparison & Findings

Based on the benchmarks executed on an NVIDIA T4 GPU, here is a detailed analysis of the results:

### 1. The CUDA Success Stories: Sort & Join
*   **Sort (Bitonic Sort)**: The GPU implementation outperformed the CPU by **4x to 8x**. Unlike the CPU's recursive merge sort, the GPU's Bitonic Sort network is designed for massive parallelism, making it the clear winner for large datasets.
*   **Join (Hash Join)**: At scales up to 2 million records, the GPU achieved **over 9x speedup**. The ability of the GPU to perform thousands of simultaneous hash probes makes it ideal for relational joins.

### 2. The "PCIe Tax" (Select & Aggregate)
*   For simpler operations like **Select (Filtering)**, the **OpenMP (CPU)** implementation often remained faster than CUDA.
*   **Why?**: Moving 5 million records from System RAM to GPU VRAM takes more time than the actual filtering work. This demonstrates that for "computationally thin" operations, the overhead of data transfer (PCIe bottleneck) can outweigh the benefits of GPU cores.

### 3. The 5M Record "Join Spike" (Memory Constraints)
*   At 5 million records, the CUDA Join time increased dramatically (from ~13ms to ~140,000ms).
*   **Reasoning**: This is a classic example of an **Algorithm-Memory mismatch**. The GPU hash table was sized for ~2 million entries. At 5 million records, the table hit a 100% load factor, causing infinite hash collisions and linear probing loops. 
*   **HPC Insight**: This highlights that in High-Performance Computing, algorithm tuning must account for the physical memory constraints of the device.

### 4. Summary Recommendation
| Operator | Preferred Mode | Reason |
| :--- | :--- | :--- |
| **SELECT** | **OpenMP** | Avoids data transfer overhead for simple scans. |
| **AGGREGATE** | **OpenMP** | High cache locality on CPU is efficient for simple math. |
| **SORT** | **CUDA** | Highly parallelizable comparisons favor GPU cores. |
| **JOIN** | **CUDA** | Massive parallel lookup capability (within memory limits). |
