/*
 * Parallel Database Query Optimization - GPU (CUDA) Implementation
 * CUDA-accelerated versions of database query operators
 * Operations: SELECT, AGGREGATION, SORT, JOIN
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime.h>
#include <time.h>

#define NUM_DEPARTMENTS 20
#define SALARY_MIN 20000.0f
#define SALARY_MAX 200000.0f
#define SELECT_THRESHOLD 100000.0f
#define HASH_SIZE 1000003
#define BLOCK_SIZE 256

/* ===================== DATA STRUCTURES ===================== */

typedef struct {
    int id;
    int dept_id;
    float salary;
    int age;
    float score;
} Record;

typedef struct {
    double sum;
    int count;
    float min_val;
    float max_val;
} AggResult;

/* ===================== HOST HELPERS ===================== */

void generate_data(Record *data, int n, unsigned int seed) {
    srand(seed);
    for (int i = 0; i < n; i++) {
        data[i].id = i;
        data[i].dept_id = rand() % NUM_DEPARTMENTS;
        data[i].salary = SALARY_MIN + ((float)rand() / RAND_MAX) * (SALARY_MAX - SALARY_MIN);
        data[i].age = 20 + rand() % 46;
        data[i].score = ((float)rand() / RAND_MAX) * 100.0f;
    }
}

void generate_join_table(Record *src, int n, Record *dst, int m, unsigned int seed) {
    srand(seed);
    for (int i = 0; i < m; i++) {
        dst[i] = src[rand() % n];
        dst[i].salary *= 1.1f;
    }
}

#define CUDA_CHECK(call) { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
}

/* ===================== CUDA SELECT ===================== */

__global__ void select_kernel(Record *data, int *flags, int n, float threshold) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        flags[idx] = (data[idx].salary > threshold) ? 1 : 0;
    }
}

/* Simple inclusive prefix sum - Hillis-Steele style (for moderate sizes) */
__global__ void prefix_sum_kernel(int *input, int *output, int n) {
    extern __shared__ int temp[];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;

    temp[tid] = (gid < n) ? input[gid] : 0;
    __syncthreads();

    for (int stride = 1; stride < blockDim.x; stride *= 2) {
        int val = 0;
        if (tid >= stride) val = temp[tid - stride];
        __syncthreads();
        temp[tid] += val;
        __syncthreads();
    }
    if (gid < n) output[gid] = temp[tid];
}

__global__ void scatter_kernel(Record *data, Record *result, int *flags, int *prefix, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n && flags[idx]) {
        int pos = prefix[idx] - 1;
        result[pos] = data[idx];
    }
}

int cuda_select(Record *h_data, int n, float threshold) {
    Record *d_data, *d_result;
    int *d_flags, *d_prefix;

    CUDA_CHECK(cudaMalloc(&d_data, n * sizeof(Record)));
    CUDA_CHECK(cudaMalloc(&d_result, n * sizeof(Record)));
    CUDA_CHECK(cudaMalloc(&d_flags, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_prefix, n * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_data, h_data, n * sizeof(Record), cudaMemcpyHostToDevice));

    int grid = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;

    /* Mark qualifying rows */
    select_kernel<<<grid, BLOCK_SIZE>>>(d_data, d_flags, n, threshold);

    /* Compute prefix sum on CPU (simple and reliable) */
    int *h_flags = (int *)malloc(n * sizeof(int));
    int *h_prefix = (int *)malloc(n * sizeof(int));
    CUDA_CHECK(cudaMemcpy(h_flags, d_flags, n * sizeof(int), cudaMemcpyDeviceToHost));

    h_prefix[0] = h_flags[0];
    for (int i = 1; i < n; i++) h_prefix[i] = h_prefix[i-1] + h_flags[i];
    int count = h_prefix[n-1];

    CUDA_CHECK(cudaMemcpy(d_prefix, h_prefix, n * sizeof(int), cudaMemcpyHostToDevice));

    /* Scatter results */
    scatter_kernel<<<grid, BLOCK_SIZE>>>(d_data, d_result, d_flags, d_prefix, n);
    CUDA_CHECK(cudaDeviceSynchronize());

    free(h_flags); free(h_prefix);
    cudaFree(d_data); cudaFree(d_result); cudaFree(d_flags); cudaFree(d_prefix);
    return count;
}

/* ===================== CUDA AGGREGATION ===================== */

__global__ void agg_kernel(Record *data, int n,
                           double *g_sums, int *g_counts,
                           float *g_mins, float *g_maxs) {
    __shared__ double s_sums[NUM_DEPARTMENTS];
    __shared__ int s_counts[NUM_DEPARTMENTS];
    __shared__ float s_mins[NUM_DEPARTMENTS];
    __shared__ float s_maxs[NUM_DEPARTMENTS];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;

    /* Initialize shared memory (first NUM_DEPARTMENTS threads) */
    if (tid < NUM_DEPARTMENTS) {
        s_sums[tid] = 0.0;
        s_counts[tid] = 0;
        s_mins[tid] = SALARY_MAX + 1;
        s_maxs[tid] = SALARY_MIN - 1;
    }
    __syncthreads();

    if (gid < n) {
        int d = data[gid].dept_id;
        atomicAdd(&s_sums[d], (double)data[gid].salary);
        atomicAdd(&s_counts[d], 1);
        atomicMin((int*)&s_mins[d], __float_as_int(data[gid].salary));
        /* For max, negate and use atomicMin trick doesn't work cleanly, use atomicMax on int repr */
        atomicMax((int*)&s_maxs[d], __float_as_int(data[gid].salary));
    }
    __syncthreads();

    /* Write block results to global memory */
    if (tid < NUM_DEPARTMENTS) {
        atomicAdd(&g_sums[tid], s_sums[tid]);
        atomicAdd(&g_counts[tid], s_counts[tid]);
        atomicMin((int*)&g_mins[tid], __float_as_int(s_mins[tid]));
        atomicMax((int*)&g_maxs[tid], __float_as_int(s_maxs[tid]));
    }
}

void cuda_aggregate(Record *h_data, int n, AggResult *h_results) {
    Record *d_data;
    double *d_sums;
    int *d_counts;
    float *d_mins, *d_maxs;

    CUDA_CHECK(cudaMalloc(&d_data, n * sizeof(Record)));
    CUDA_CHECK(cudaMalloc(&d_sums, NUM_DEPARTMENTS * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_counts, NUM_DEPARTMENTS * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_mins, NUM_DEPARTMENTS * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_maxs, NUM_DEPARTMENTS * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_data, h_data, n * sizeof(Record), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_sums, 0, NUM_DEPARTMENTS * sizeof(double)));
    CUDA_CHECK(cudaMemset(d_counts, 0, NUM_DEPARTMENTS * sizeof(int)));

    /* Init mins to large, maxs to small */
    float init_min = SALARY_MAX + 1, init_max = SALARY_MIN - 1;
    float h_mins_init[NUM_DEPARTMENTS], h_maxs_init[NUM_DEPARTMENTS];
    for (int i = 0; i < NUM_DEPARTMENTS; i++) { h_mins_init[i] = init_min; h_maxs_init[i] = init_max; }
    CUDA_CHECK(cudaMemcpy(d_mins, h_mins_init, NUM_DEPARTMENTS * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_maxs, h_maxs_init, NUM_DEPARTMENTS * sizeof(float), cudaMemcpyHostToDevice));

    int grid = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    agg_kernel<<<grid, BLOCK_SIZE>>>(d_data, n, d_sums, d_counts, d_mins, d_maxs);
    CUDA_CHECK(cudaDeviceSynchronize());

    double h_sums[NUM_DEPARTMENTS]; int h_counts[NUM_DEPARTMENTS];
    float h_mins[NUM_DEPARTMENTS], h_maxs[NUM_DEPARTMENTS];
    CUDA_CHECK(cudaMemcpy(h_sums, d_sums, NUM_DEPARTMENTS * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_counts, d_counts, NUM_DEPARTMENTS * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_mins, d_mins, NUM_DEPARTMENTS * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_maxs, d_maxs, NUM_DEPARTMENTS * sizeof(float), cudaMemcpyDeviceToHost));

    for (int d = 0; d < NUM_DEPARTMENTS; d++) {
        h_results[d].sum = h_sums[d]; h_results[d].count = h_counts[d];
        h_results[d].min_val = h_mins[d]; h_results[d].max_val = h_maxs[d];
    }

    cudaFree(d_data); cudaFree(d_sums); cudaFree(d_counts); cudaFree(d_mins); cudaFree(d_maxs);
}

/* ===================== CUDA SORT (Bitonic Sort) ===================== */

__global__ void bitonic_sort_step(float *keys, int *indices, int j, int k, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    int ixj = i ^ j;
    if (ixj > i) {
        if ((i & k) == 0) {
            if (ixj < n && keys[i] > keys[ixj]) {
                float tmp = keys[i]; keys[i] = keys[ixj]; keys[ixj] = tmp;
                int ti = indices[i]; indices[i] = indices[ixj]; indices[ixj] = ti;
            }
        } else {
            if (ixj < n && keys[i] < keys[ixj]) {
                float tmp = keys[i]; keys[i] = keys[ixj]; keys[ixj] = tmp;
                int ti = indices[i]; indices[i] = indices[ixj]; indices[ixj] = ti;
            }
        }
    }
}

void cuda_sort(Record *h_data, int n) {
    /* Extract salary keys and indices */
    float *h_keys = (float *)malloc(n * sizeof(float));
    int *h_idx = (int *)malloc(n * sizeof(int));
    for (int i = 0; i < n; i++) { h_keys[i] = h_data[i].salary; h_idx[i] = i; }

    /* Pad to next power of 2 for bitonic sort */
    int padded = 1;
    while (padded < n) padded <<= 1;

    float *d_keys; int *d_idx;
    CUDA_CHECK(cudaMalloc(&d_keys, padded * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_idx, padded * sizeof(int)));

    /* Fill padded area with large values */
    float *h_padded_keys = (float *)malloc(padded * sizeof(float));
    int *h_padded_idx = (int *)malloc(padded * sizeof(int));
    memcpy(h_padded_keys, h_keys, n * sizeof(float));
    memcpy(h_padded_idx, h_idx, n * sizeof(int));
    for (int i = n; i < padded; i++) { h_padded_keys[i] = 1e30f; h_padded_idx[i] = -1; }

    CUDA_CHECK(cudaMemcpy(d_keys, h_padded_keys, padded * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_idx, h_padded_idx, padded * sizeof(int), cudaMemcpyHostToDevice));

    int grid = (padded + BLOCK_SIZE - 1) / BLOCK_SIZE;

    for (int k = 2; k <= padded; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            bitonic_sort_step<<<grid, BLOCK_SIZE>>>(d_keys, d_idx, j, k, padded);
            CUDA_CHECK(cudaDeviceSynchronize());
        }
    }

    free(h_keys); free(h_idx); free(h_padded_keys); free(h_padded_idx);
    cudaFree(d_keys); cudaFree(d_idx);
}

/* ===================== CUDA JOIN (Hash Join) ===================== */

/* Simple GPU hash table using open addressing */
#define GPU_HT_SIZE 2000003

__global__ void build_ht_kernel(Record *t1, int n1, int *ht_keys, int *ht_vals) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n1) return;

    int key = t1[idx].id;
    int h = key % GPU_HT_SIZE;
    if (h < 0) h += GPU_HT_SIZE;

    /* Linear probing */
    for (int i = 0; i < GPU_HT_SIZE; i++) {
        int slot = (h + i) % GPU_HT_SIZE;
        int old = atomicCAS(&ht_keys[slot], -1, key);
        if (old == -1 || old == key) {
            ht_vals[slot] = idx;
            return;
        }
    }
}

__global__ void probe_ht_kernel(Record *t2, int n2, int *ht_keys, int *ht_vals, int *match_count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n2) return;

    int key = t2[idx].id;
    int h = key % GPU_HT_SIZE;
    if (h < 0) h += GPU_HT_SIZE;

    for (int i = 0; i < GPU_HT_SIZE; i++) {
        int slot = (h + i) % GPU_HT_SIZE;
        if (ht_keys[slot] == -1) break;
        if (ht_keys[slot] == key) {
            atomicAdd(match_count, 1);
            break;
        }
    }
}

int cuda_join(Record *h_t1, int n1, Record *h_t2, int n2) {
    Record *d_t1, *d_t2;
    int *d_ht_keys, *d_ht_vals, *d_count;

    CUDA_CHECK(cudaMalloc(&d_t1, n1 * sizeof(Record)));
    CUDA_CHECK(cudaMalloc(&d_t2, n2 * sizeof(Record)));
    CUDA_CHECK(cudaMalloc(&d_ht_keys, GPU_HT_SIZE * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_ht_vals, GPU_HT_SIZE * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_count, sizeof(int)));

    CUDA_CHECK(cudaMemcpy(d_t1, h_t1, n1 * sizeof(Record), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_t2, h_t2, n2 * sizeof(Record), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_ht_keys, -1, GPU_HT_SIZE * sizeof(int)));  /* -1 = empty */
    CUDA_CHECK(cudaMemset(d_count, 0, sizeof(int)));

    int grid1 = (n1 + BLOCK_SIZE - 1) / BLOCK_SIZE;
    int grid2 = (n2 + BLOCK_SIZE - 1) / BLOCK_SIZE;

    build_ht_kernel<<<grid1, BLOCK_SIZE>>>(d_t1, n1, d_ht_keys, d_ht_vals);
    CUDA_CHECK(cudaDeviceSynchronize());

    probe_ht_kernel<<<grid2, BLOCK_SIZE>>>(d_t2, n2, d_ht_keys, d_ht_vals, d_count);
    CUDA_CHECK(cudaDeviceSynchronize());

    int h_count;
    CUDA_CHECK(cudaMemcpy(&h_count, d_count, sizeof(int), cudaMemcpyDeviceToHost));

    cudaFree(d_t1); cudaFree(d_t2); cudaFree(d_ht_keys); cudaFree(d_ht_vals); cudaFree(d_count);
    return h_count;
}

/* ===================== MAIN ===================== */

int main(int argc, char *argv[]) {
    if (argc < 3) {
        printf("Usage: %s <operation> <data_size>\n", argv[0]);
        return 1;
    }

    char *op = argv[1];
    int n = atoi(argv[2]);

    Record *data = (Record *)malloc(n * sizeof(Record));
    generate_data(data, n, 42);

    cudaEvent_t start, stop;
    cudaEventCreate(&start); cudaEventCreate(&stop);
    float gpu_ms;

    if (strcmp(op, "select") == 0) {
        cudaEventRecord(start);
        int count = cuda_select(data, n, SELECT_THRESHOLD);
        cudaEventRecord(stop); cudaEventSynchronize(stop);
        cudaEventElapsedTime(&gpu_ms, start, stop);
        printf("RESULT|select|cuda|%d|%.4f|%d\n", n, gpu_ms, count);
    }
    else if (strcmp(op, "aggregate") == 0) {
        AggResult results[NUM_DEPARTMENTS];
        cudaEventRecord(start);
        cuda_aggregate(data, n, results);
        cudaEventRecord(stop); cudaEventSynchronize(stop);
        cudaEventElapsedTime(&gpu_ms, start, stop);
        printf("RESULT|aggregate|cuda|%d|%.4f|%d\n", n, gpu_ms, (int)results[0].sum);
    }
    else if (strcmp(op, "sort") == 0) {
        Record *copy = (Record *)malloc(n * sizeof(Record));
        memcpy(copy, data, n * sizeof(Record));
        cudaEventRecord(start);
        cuda_sort(copy, n);
        cudaEventRecord(stop); cudaEventSynchronize(stop);
        cudaEventElapsedTime(&gpu_ms, start, stop);
        printf("RESULT|sort|cuda|%d|%.4f|0\n", n, gpu_ms);
        free(copy);
    }
    else if (strcmp(op, "join") == 0) {
        int m = n / 5;
        Record *t2 = (Record *)malloc(m * sizeof(Record));
        generate_join_table(data, n, t2, m, 99);
        cudaEventRecord(start);
        int matches = cuda_join(data, n, t2, m);
        cudaEventRecord(stop); cudaEventSynchronize(stop);
        cudaEventElapsedTime(&gpu_ms, start, stop);
        printf("RESULT|join|cuda|%d|%.4f|%d\n", n, gpu_ms, matches);
        free(t2);
    }

    free(data);
    cudaEventDestroy(start); cudaEventDestroy(stop);
    return 0;
}
