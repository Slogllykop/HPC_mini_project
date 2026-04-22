/*
 * Parallel Database Query Optimization - CPU Implementation
 * Serial and OpenMP parallel versions of database query operators
 * Operations: SELECT, AGGREGATION, SORT, JOIN
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#include <math.h>
#include <time.h>

#define NUM_DEPARTMENTS 20
#define SALARY_MIN 20000.0f
#define SALARY_MAX 200000.0f
#define SELECT_THRESHOLD 100000.0f
#define HASH_SIZE 1000003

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

typedef struct HashEntry {
    int key;
    int value_idx;
    struct HashEntry *next;
} HashEntry;

/* ===================== DATA GENERATION ===================== */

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

/* ===================== SERIAL IMPLEMENTATIONS ===================== */

int serial_select(Record *data, int n, float threshold, Record *result) {
    int count = 0;
    for (int i = 0; i < n; i++) {
        if (data[i].salary > threshold) {
            result[count++] = data[i];
        }
    }
    return count;
}

void serial_aggregate(Record *data, int n, AggResult *results) {
    for (int d = 0; d < NUM_DEPARTMENTS; d++) {
        results[d].sum = 0; results[d].count = 0;
        results[d].min_val = SALARY_MAX + 1;
        results[d].max_val = SALARY_MIN - 1;
    }
    for (int i = 0; i < n; i++) {
        int d = data[i].dept_id;
        results[d].sum += data[i].salary;
        results[d].count++;
        if (data[i].salary < results[d].min_val) results[d].min_val = data[i].salary;
        if (data[i].salary > results[d].max_val) results[d].max_val = data[i].salary;
    }
}

void merge(Record *arr, Record *temp, int l, int m, int r) {
    int i = l, j = m + 1, k = l;
    while (i <= m && j <= r) {
        if (arr[i].salary <= arr[j].salary) temp[k++] = arr[i++];
        else temp[k++] = arr[j++];
    }
    while (i <= m) temp[k++] = arr[i++];
    while (j <= r) temp[k++] = arr[j++];
    memcpy(arr + l, temp + l, (r - l + 1) * sizeof(Record));
}

void serial_merge_sort(Record *arr, Record *temp, int l, int r) {
    if (l < r) {
        int m = l + (r - l) / 2;
        serial_merge_sort(arr, temp, l, m);
        serial_merge_sort(arr, temp, m + 1, r);
        merge(arr, temp, l, m, r);
    }
}

int serial_join(Record *t1, int n1, Record *t2, int n2) {
    HashEntry **table = (HashEntry **)calloc(HASH_SIZE, sizeof(HashEntry *));
    for (int i = 0; i < n1; i++) {
        int h = t1[i].id % HASH_SIZE;
        HashEntry *e = (HashEntry *)malloc(sizeof(HashEntry));
        e->key = t1[i].id; e->value_idx = i;
        e->next = table[h]; table[h] = e;
    }
    int matches = 0;
    for (int i = 0; i < n2; i++) {
        int h = t2[i].id % HASH_SIZE;
        HashEntry *e = table[h];
        while (e) {
            if (e->key == t2[i].id) { matches++; break; }
            e = e->next;
        }
    }
    for (int i = 0; i < HASH_SIZE; i++) {
        HashEntry *e = table[i];
        while (e) { HashEntry *t = e; e = e->next; free(t); }
    }
    free(table);
    return matches;
}

/* ===================== OPENMP IMPLEMENTATIONS ===================== */

int omp_select(Record *data, int n, float threshold, Record *result) {
    int num_threads;
    #pragma omp parallel
    { num_threads = omp_get_num_threads(); }

    int *counts = (int *)calloc(num_threads, sizeof(int));
    Record **local_res = (Record **)malloc(num_threads * sizeof(Record *));

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        int chunk = (n + num_threads - 1) / num_threads;
        int start = tid * chunk;
        int end = (start + chunk < n) ? start + chunk : n;
        local_res[tid] = (Record *)malloc((end - start) * sizeof(Record));
        int lc = 0;
        for (int i = start; i < end; i++) {
            if (data[i].salary > threshold)
                local_res[tid][lc++] = data[i];
        }
        counts[tid] = lc;
    }

    int offset = 0;
    for (int t = 0; t < num_threads; t++) {
        memcpy(result + offset, local_res[t], counts[t] * sizeof(Record));
        offset += counts[t];
        free(local_res[t]);
    }
    free(counts); free(local_res);
    return offset;
}

void omp_aggregate(Record *data, int n, AggResult *results) {
    int num_threads;
    #pragma omp parallel
    { num_threads = omp_get_num_threads(); }

    AggResult *local = (AggResult *)calloc(num_threads * NUM_DEPARTMENTS, sizeof(AggResult));
    for (int t = 0; t < num_threads; t++)
        for (int d = 0; d < NUM_DEPARTMENTS; d++) {
            local[t * NUM_DEPARTMENTS + d].min_val = SALARY_MAX + 1;
            local[t * NUM_DEPARTMENTS + d].max_val = SALARY_MIN - 1;
        }

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        AggResult *my = &local[tid * NUM_DEPARTMENTS];
        #pragma omp for
        for (int i = 0; i < n; i++) {
            int d = data[i].dept_id;
            my[d].sum += data[i].salary;
            my[d].count++;
            if (data[i].salary < my[d].min_val) my[d].min_val = data[i].salary;
            if (data[i].salary > my[d].max_val) my[d].max_val = data[i].salary;
        }
    }

    for (int d = 0; d < NUM_DEPARTMENTS; d++) {
        results[d].sum = 0; results[d].count = 0;
        results[d].min_val = SALARY_MAX + 1; results[d].max_val = SALARY_MIN - 1;
        for (int t = 0; t < num_threads; t++) {
            AggResult *lr = &local[t * NUM_DEPARTMENTS + d];
            results[d].sum += lr->sum; results[d].count += lr->count;
            if (lr->min_val < results[d].min_val) results[d].min_val = lr->min_val;
            if (lr->max_val > results[d].max_val) results[d].max_val = lr->max_val;
        }
    }
    free(local);
}

void omp_merge_sort_rec(Record *arr, Record *temp, int l, int r, int depth) {
    if (l < r) {
        if (depth <= 0) { serial_merge_sort(arr, temp, l, r); return; }
        int m = l + (r - l) / 2;
        #pragma omp task shared(arr, temp)
        omp_merge_sort_rec(arr, temp, l, m, depth - 1);
        #pragma omp task shared(arr, temp)
        omp_merge_sort_rec(arr, temp, m + 1, r, depth - 1);
        #pragma omp taskwait
        merge(arr, temp, l, m, r);
    }
}

void omp_merge_sort(Record *arr, Record *temp, int n) {
    #pragma omp parallel
    {
        #pragma omp single
        omp_merge_sort_rec(arr, temp, 0, n - 1, 4);
    }
}

int omp_join(Record *t1, int n1, Record *t2, int n2) {
    HashEntry **table = (HashEntry **)calloc(HASH_SIZE, sizeof(HashEntry *));
    for (int i = 0; i < n1; i++) {
        int h = t1[i].id % HASH_SIZE;
        HashEntry *e = (HashEntry *)malloc(sizeof(HashEntry));
        e->key = t1[i].id; e->value_idx = i;
        e->next = table[h]; table[h] = e;
    }

    int total_matches = 0;
    #pragma omp parallel for reduction(+:total_matches)
    for (int i = 0; i < n2; i++) {
        int h = t2[i].id % HASH_SIZE;
        HashEntry *e = table[h];
        while (e) {
            if (e->key == t2[i].id) { total_matches++; break; }
            e = e->next;
        }
    }

    for (int i = 0; i < HASH_SIZE; i++) {
        HashEntry *e = table[i];
        while (e) { HashEntry *t = e; e = e->next; free(t); }
    }
    free(table);
    return total_matches;
}

/* ===================== MAIN - BENCHMARK RUNNER ===================== */

int main(int argc, char *argv[]) {
    if (argc < 3) {
        printf("Usage: %s <operation> <data_size>\n", argv[0]);
        printf("Operations: select, aggregate, sort, join\n");
        return 1;
    }

    char *op = argv[1];
    int n = atoi(argv[2]);

    Record *data = (Record *)malloc(n * sizeof(Record));
    generate_data(data, n, 42);

    double t_start, t_end, serial_time, omp_time;

    if (strcmp(op, "select") == 0) {
        Record *result = (Record *)malloc(n * sizeof(Record));
        int sc, oc;

        t_start = omp_get_wtime();
        sc = serial_select(data, n, SELECT_THRESHOLD, result);
        t_end = omp_get_wtime();
        serial_time = (t_end - t_start) * 1000.0;

        t_start = omp_get_wtime();
        oc = omp_select(data, n, SELECT_THRESHOLD, result);
        t_end = omp_get_wtime();
        omp_time = (t_end - t_start) * 1000.0;

        printf("RESULT|select|serial|%d|%.4f|%d\n", n, serial_time, sc);
        printf("RESULT|select|openmp|%d|%.4f|%d\n", n, omp_time, oc);
        free(result);
    }
    else if (strcmp(op, "aggregate") == 0) {
        AggResult sr[NUM_DEPARTMENTS], or_res[NUM_DEPARTMENTS];

        t_start = omp_get_wtime();
        serial_aggregate(data, n, sr);
        t_end = omp_get_wtime();
        serial_time = (t_end - t_start) * 1000.0;

        t_start = omp_get_wtime();
        omp_aggregate(data, n, or_res);
        t_end = omp_get_wtime();
        omp_time = (t_end - t_start) * 1000.0;

        printf("RESULT|aggregate|serial|%d|%.4f|%d\n", n, serial_time, (int)sr[0].sum);
        printf("RESULT|aggregate|openmp|%d|%.4f|%d\n", n, omp_time, (int)or_res[0].sum);
    }
    else if (strcmp(op, "sort") == 0) {
        Record *copy1 = (Record *)malloc(n * sizeof(Record));
        Record *copy2 = (Record *)malloc(n * sizeof(Record));
        Record *temp = (Record *)malloc(n * sizeof(Record));
        memcpy(copy1, data, n * sizeof(Record));
        memcpy(copy2, data, n * sizeof(Record));

        t_start = omp_get_wtime();
        serial_merge_sort(copy1, temp, 0, n - 1);
        t_end = omp_get_wtime();
        serial_time = (t_end - t_start) * 1000.0;

        t_start = omp_get_wtime();
        omp_merge_sort(copy2, temp, n);
        t_end = omp_get_wtime();
        omp_time = (t_end - t_start) * 1000.0;

        printf("RESULT|sort|serial|%d|%.4f|0\n", n, serial_time);
        printf("RESULT|sort|openmp|%d|%.4f|0\n", n, omp_time);
        free(copy1); free(copy2); free(temp);
    }
    else if (strcmp(op, "join") == 0) {
        int m = n / 5;
        Record *t2 = (Record *)malloc(m * sizeof(Record));
        generate_join_table(data, n, t2, m, 99);
        int sm, om;

        t_start = omp_get_wtime();
        sm = serial_join(data, n, t2, m);
        t_end = omp_get_wtime();
        serial_time = (t_end - t_start) * 1000.0;

        t_start = omp_get_wtime();
        om = omp_join(data, n, t2, m);
        t_end = omp_get_wtime();
        omp_time = (t_end - t_start) * 1000.0;

        printf("RESULT|join|serial|%d|%.4f|%d\n", n, serial_time, sm);
        printf("RESULT|join|openmp|%d|%.4f|%d\n", n, omp_time, om);
        free(t2);
    }

    free(data);
    return 0;
}
