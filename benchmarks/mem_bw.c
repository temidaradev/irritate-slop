#define _GNU_SOURCE
#include <immintrin.h>
#include <omp.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

typedef struct {
    int cpu;
    int tier; /* 0 = P-core (cpu_core), 1 = E-core (cpu_atom), 2 = LPE-core (cpu_lowpower) */
    int core;
} CpuTopo;

static int cmp_topo(const void *a, const void *b) {
    const CpuTopo *x = (const CpuTopo *)a;
    const CpuTopo *y = (const CpuTopo *)b;
    if (x->tier != y->tier) return x->tier - y->tier;
    if (x->core != y->core) return x->core - y->core;
    return x->cpu - y->cpu;
}

static void mark_cpulist_tier(const char *path, int *tiers, int max_cpus, int tier_val) {
    FILE *f = fopen(path, "r");
    if (!f) return;
    char buf[512];
    if (fgets(buf, sizeof(buf), f)) {
        char *p = buf;
        while (*p) {
            int a = -1, b = -1;
            if (sscanf(p, "%d-%d", &a, &b) == 2) {
                for (int c = a; c <= b && c < max_cpus; c++) {
                    if (c >= 0) tiers[c] = tier_val;
                }
            } else if (sscanf(p, "%d", &a) == 1) {
                if (a >= 0 && a < max_cpus) tiers[a] = tier_val;
            }
            while (*p && *p != ',') p++;
            if (*p == ',') p++;
        }
    }
    fclose(f);
}

/* Build CPU order with P-cores -> E-cores -> LPE-cores, physical cores before SMT siblings */
static int get_physical_first_cpus(int *out, int max_cpus) {
    int nproc = (int)sysconf(_SC_NPROCESSORS_ONLN);
    if (nproc > max_cpus) nproc = max_cpus;
    int tiers[256];
    for (int i = 0; i < 256; i++) tiers[i] = 0;
    mark_cpulist_tier("/sys/devices/cpu_core/cpus", tiers, 256, 0);
    mark_cpulist_tier("/sys/devices/cpu_atom/cpus", tiers, 256, 1);
    mark_cpulist_tier("/sys/devices/cpu_lowpower/cpus", tiers, 256, 2);

    CpuTopo topo[256];
    int n = 0;
    for (int i = 0; i < nproc && i < 256; i++) {
        char path[128];
        snprintf(path, sizeof(path),
                 "/sys/devices/system/cpu/cpu%d/topology/core_id", i);
        FILE *f = fopen(path, "r");
        int core = i;
        if (f) {
            if (fscanf(f, "%d", &core) != 1) core = i;
            fclose(f);
        }
        topo[n].cpu = i;
        topo[n].tier = tiers[i];
        topo[n].core = core;
        n++;
    }
    qsort(topo, (size_t)n, sizeof(CpuTopo), cmp_topo);

    int used[256] = {0};
    int count = 0;
    /* Pass 1: one CPU per unique core_id */
    for (int i = 0; i < n; i++) {
        int dup = 0;
        for (int j = 0; j < count; j++) {
            for (int k = 0; k < n; k++) {
                if (topo[k].cpu == out[j] && topo[k].core == topo[i].core) {
                    dup = 1;
                    break;
                }
            }
            if (dup) break;
        }
        if (!dup) {
            out[count++] = topo[i].cpu;
            used[i] = 1;
        }
    }
    /* Pass 2: remaining SMT siblings */
    for (int i = 0; i < n; i++) {
        if (!used[i]) {
            out[count++] = topo[i].cpu;
        }
    }
    return count;
}

static void pin_to_cpu(int cpu) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    sched_setaffinity(0, sizeof(set), &set);
}

static void *alloc_huge(size_t bytes) {
    size_t aligned = (bytes + 4095) & ~(size_t)4095;
    void *p = NULL;
    if (posix_memalign(&p, 2 * 1024 * 1024, aligned) != 0) {
        return NULL;
    }
    madvise(p, aligned, MADV_HUGEPAGE);
    return p;
}

static double bench_read_simd(const double *buf, size_t n_doubles, int threads,
                              const int *cpu_order, int reps, const char **isa_out) {
    volatile double global_sink = 0.0;
    double best_bw = 0.0;
    double bytes = (double)n_doubles * (double)sizeof(double);
#if defined(__AVX512F__)
    *isa_out = "AVX-512";
#elif defined(__AVX2__)
    *isa_out = "AVX2";
#else
    *isa_out = "Scalar";
#endif

    omp_set_num_threads(threads);
    for (int r = 0; r < reps; r++) {
        double t0 = now_sec();
        double total = 0.0;
        #pragma omp parallel reduction(+:total)
        {
            int tid = omp_get_thread_num();
            pin_to_cpu(cpu_order[tid]);
            size_t chunk = (n_doubles / (size_t)threads) & ~(size_t)31;
            size_t start = (size_t)tid * chunk;
            size_t end = (tid == threads - 1) ? (n_doubles & ~(size_t)31) : (start + chunk);

#if defined(__AVX512F__)
            __m512d s0 = _mm512_setzero_pd();
            __m512d s1 = _mm512_setzero_pd();
            __m512d s2 = _mm512_setzero_pd();
            __m512d s3 = _mm512_setzero_pd();

            for (size_t i = start; i < end; i += 32) {
                s0 = _mm512_add_pd(s0, _mm512_load_pd(buf + i));
                s1 = _mm512_add_pd(s1, _mm512_load_pd(buf + i + 8));
                s2 = _mm512_add_pd(s2, _mm512_load_pd(buf + i + 16));
                s3 = _mm512_add_pd(s3, _mm512_load_pd(buf + i + 24));
            }
            s0 = _mm512_add_pd(_mm512_add_pd(s0, s1), _mm512_add_pd(s2, s3));
            total += _mm512_reduce_add_pd(s0);
#elif defined(__AVX2__)
            __m256d s0 = _mm256_setzero_pd();
            __m256d s1 = _mm256_setzero_pd();
            __m256d s2 = _mm256_setzero_pd();
            __m256d s3 = _mm256_setzero_pd();

            for (size_t i = start; i < end; i += 16) {
                s0 = _mm256_add_pd(s0, _mm256_load_pd(buf + i));
                s1 = _mm256_add_pd(s1, _mm256_load_pd(buf + i + 4));
                s2 = _mm256_add_pd(s2, _mm256_load_pd(buf + i + 8));
                s3 = _mm256_add_pd(s3, _mm256_load_pd(buf + i + 12));
            }
            s0 = _mm256_add_pd(_mm256_add_pd(s0, s1), _mm256_add_pd(s2, s3));
            double tmp[4];
            _mm256_storeu_pd(tmp, s0);
            total += tmp[0] + tmp[1] + tmp[2] + tmp[3];
#else
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
            for (size_t i = start; i < end; i += 4) {
                s0 += buf[i];
                s1 += buf[i + 1];
                s2 += buf[i + 2];
                s3 += buf[i + 3];
            }
            total += s0 + s1 + s2 + s3;
#endif
        }
        double t1 = now_sec();
        global_sink += total;
        double bw = (bytes / (t1 - t0)) / 1e9;
        if (r > 0 && bw > best_bw) best_bw = bw; /* skip r==0 warmup */
    }
    (void)global_sink;
    return best_bw;
}

static void bench_stream(double *a, double *b, double *c, size_t n_doubles,
                         int threads, const int *cpu_order,
                         double *copy_gb, double *triad_gb) {
    double best_copy = 0.0, best_triad = 0.0;
    double bytes_copy = 2.0 * (double)n_doubles * (double)sizeof(double);
    double bytes_triad = 3.0 * (double)n_doubles * (double)sizeof(double);
    const double scalar = 3.0;

    omp_set_num_threads(threads);
    for (int r = 0; r < 6; r++) {
        double t0 = now_sec();
        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            pin_to_cpu(cpu_order[tid]);
            #pragma omp for schedule(static)
            for (size_t i = 0; i < n_doubles; i++) {
                c[i] = a[i];
            }
        }
        double t1 = now_sec();
        double bw = (bytes_copy / (t1 - t0)) / 1e9;
        if (r > 0 && bw > best_copy) best_copy = bw;

        t0 = now_sec();
        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            pin_to_cpu(cpu_order[tid]);
            #pragma omp for schedule(static)
            for (size_t i = 0; i < n_doubles; i++) {
                a[i] = b[i] + scalar * c[i];
            }
        }
        t1 = now_sec();
        bw = (bytes_triad / (t1 - t0)) / 1e9;
        if (r > 0 && bw > best_triad) best_triad = bw;
    }
    *copy_gb = best_copy;
    *triad_gb = best_triad;
}

typedef struct Node {
    struct Node *next;
    uint8_t pad[120];
} Node;

static uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static double bench_dram_latency_ns(int cpu, size_t bytes, size_t steps) {
    pin_to_cpu(cpu);
    size_t n = bytes / sizeof(Node);
    Node *nodes = (Node *)alloc_huge(n * sizeof(Node));
    uint32_t *perm = (uint32_t *)malloc(n * sizeof(uint32_t));
    if (!nodes || !perm) return -1.0;

    for (size_t i = 0; i < n; i++) perm[i] = (uint32_t)i;
    uint64_t rng = 0x123456789abcdef0ULL;
    /* Sattolo-style Fisher-Yates shuffle -> single cycle across all nodes */
    for (size_t i = n - 1; i > 0; i--) {
        size_t j = (size_t)(xorshift64(&rng) % (i + 1));
        uint32_t tmp = perm[i];
        perm[i] = perm[j];
        perm[j] = tmp;
    }
    for (size_t i = 0; i < n; i++) {
        nodes[perm[i]].next = &nodes[perm[(i + 1) % n]];
    }
    free(perm);

    /* Warmup */
    Node *p = &nodes[0];
    for (size_t i = 0; i < 100000; i++) p = p->next;

    double t0 = now_sec();
    for (size_t i = 0; i < steps; i++) {
        p = p->next;
    }
    double t1 = now_sec();
    volatile uintptr_t sink = (uintptr_t)p;
    (void)sink;

    free(nodes);
    return ((t1 - t0) * 1e9) / (double)steps;
}

int main(void) {
    int cpu_order[256];
    int ncpus = get_physical_first_cpus(cpu_order, 256);
    printf("CPU affinity order (physical cores first): ");
    for (int i = 0; i < ncpus; i++) printf("%d%s", cpu_order[i], (i + 1 == ncpus) ? "\n" : ",");

    /* 1 GiB read buffer (10.6x 96 MiB L3) */
    const size_t read_bytes = 1024ULL * 1024ULL * 1024ULL;
    const size_t n_read = read_bytes / sizeof(double);
    double *rbuf = (double *)alloc_huge(read_bytes);
    if (!rbuf) {
        fprintf(stderr, "Allocation failed\n");
        return 1;
    }
    omp_set_num_threads(8);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n_read; i++) {
        rbuf[i] = (double)(i & 1023) * 0.001;
    }

    const char *isa = "SIMD";
    printf("\n=== Pure SIMD Multi-Core DRAM Read (1024 MiB buffer, >10x L3) ===\n");
    printf("%-8s  %12s  %12s  %s\n", "Threads", "Read (GB/s)", "Read (GiB/s)", "ISA");
    int tlist[] = {1, 4, 6, 8, 10, 12, 14, 16};
    for (int k = 0; k < 8; k++) {
        int t = tlist[k];
        if (t > ncpus) continue;
        double gb = bench_read_simd(rbuf, n_read, t, cpu_order, 7, &isa);
        printf("%-8d  %12.2f  %12.2f  %s\n", t, gb, gb * 1e9 / (1024.0 * 1024.0 * 1024.0), isa);
    }
    free(rbuf);

    /* STREAM arrays: 3 x 512 MiB = 1.5 GiB total */
    const size_t s_bytes = 512ULL * 1024ULL * 1024ULL;
    const size_t n_s = s_bytes / sizeof(double);
    double *a = (double *)alloc_huge(s_bytes);
    double *b = (double *)alloc_huge(s_bytes);
    double *c = (double *)alloc_huge(s_bytes);
    if (!a || !b || !c) {
        fprintf(stderr, "STREAM allocation failed\n");
        return 1;
    }
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n_s; i++) {
        a[i] = 1.0;
        b[i] = 2.0;
        c[i] = 0.0;
    }

    printf("\n=== STREAM Copy / Triad (3 x 512 MiB = 1.5 GiB) ===\n");
    printf("%-8s  %12s  %12s\n", "Threads", "Copy (GB/s)", "Triad (GB/s)");
    int slist[] = {6, 8, 10, 14, 16};
    for (int k = 0; k < 5; k++) {
        int t = slist[k];
        if (t > ncpus) continue;
        double cp = 0.0, tr = 0.0;
        bench_stream(a, b, c, n_s, t, cpu_order, &cp, &tr);
        printf("%-8d  %12.2f  %12.2f\n", t, cp, tr);
    }
    free(a);
    free(b);
    free(c);

    printf("\n=== Random Pointer-Chase DRAM Latency (512 MiB, 128B stride, 2M THP) ===\n");
    double lat = bench_dram_latency_ns(cpu_order[0], 512ULL * 1024ULL * 1024ULL, 10000000ULL);
    printf("Measured random DRAM latency: %.2f ns\n", lat);
    return 0;
}
