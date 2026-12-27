# SPDX-License-Identifier: AGPL-3.0-only
"""INT8 block-quantized matrix kernels (Q8: blocks of 32 along K, one FP32 scale per block).

Decode is memory-bandwidth bound: a one-row step reads every weight it touches once. An INT8
weight is 1.125 bytes with its block scale, against 4 for FP32 and 2 for BF16. The matmul has to
read those bytes at memory speed to gain anything, and torch's own INT8 weight-only op
(`_weight_int8pack_mm`) widens each weight to FP32 first and runs well below memory speed on
the CPUs measured. So this module compiles a small C kernel once per host and multiplies with
integer dot-product instructions: NEON `sdot` on ARMv8.2+ (Graviton 2+, Apple M-series, recent
phones), AVX2 on x86, plain C elsewhere.

  * Weights: int8 per 32-block with an FP32 scale, symmetric, round to nearest. They are repacked
    in groups of 4 rows (block b of rows 4g..4g+3 side by side), so one pass over memory feeds 4
    output rows and the scale arithmetic runs once per 4 rows.
  * Activations: quantized on the fly into the same blocks, twice: x ~= s * (q1 + q2 / 256), q2 the
    int8 rounding of what q1 left over. About 15 bits, so the error is the weights' alone (a
    single int8 pass changed Granite's greedy text about 3x as often), and both passes fold into
    one integer sum per block (256 * dot(w, q1) + dot(w, q2)).
  * The SwiGLU expert runs in one call: gate+up, SiLU, down, with no torch op between them.
  * Many rows (batched decode, prefill) go 4 at a time through each weight block, so a block is
    read once per 4 rows; each row's sums run in the one-row order, so a row's output is the same
    bits however many rows share the call.
  * Calls split their output rows over a persistent worker pool (started on first need, asleep
    between calls) on the number of threads the caller gives (`use_threads`, else torch's, which a
    node sets with --torch-threads; it was one thread whatever was set before).
  * Past gemm_rows() rows (a prefill) an expert call dequantizes its weights to FP32 and runs BLAS
    matmuls instead: a GEMM reuses each weight across all rows, which wins once rows are many.
  * The same library has an FP16-weight SwiGLU (swiglu_f16): the expert files' own FP16 weights,
    2 bytes each, widened to FP32 in the kernel, so lossless against the FP32 kernel. torch's FP16
    matmul is fast on Apple silicon and 59-110x slower than FP32 on Graviton; this one is near
    bandwidth speed on both.

The library is built with the system C compiler into ~/.brahma/cache/kernels, named by a hash of
the source, flags and CPU, and checked against the torch reference before it is used. Without a
compiler, or with BRAHMA_NATIVE_KERNELS=0, the same quantized weights are multiplied by a torch
fallback that dequantizes per call: the same numbers within float rounding, and slow, so `auto`
precision, which compares measured costs, won't pick it.
"""
from __future__ import annotations

import ctypes
import hashlib
import logging
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import threading

import torch
import torch.nn.functional as F

log = logging.getLogger("brahma.qkern")

QB = 32          # weights per block along K
RG = 4           # rows per packed group

_SRC = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <time.h>
#include <stdatomic.h>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#if defined(__AVX2__)
#include <immintrin.h>
#endif

#define QB 32
#define RG 4

int bq_features(void) {
    int f = 0;
#if defined(__ARM_FEATURE_DOTPROD)
    f |= 1;
#endif
#if defined(__AVX2__)
    f |= 2;
#endif
    return f;
}

/* Activation row x[K] -> q1, q2 [K] int8 and s [K/QB]: x ~= s * (q1 + q2/256) per block. */
static void quant_row(const float *x, int K, int8_t *q1, int8_t *q2, float *s) {
    for (int b = 0; b < K / QB; b++) {
        const float *xb = x + b * QB;
        float amax = 0.f;
        for (int i = 0; i < QB; i++) { float a = fabsf(xb[i]); amax = a > amax ? a : amax; }
        float d = amax / 127.f, id = d > 0.f ? 1.f / d : 0.f;
        s[b] = d;
        for (int i = 0; i < QB; i++) {
            float q = (float)lrintf(xb[i] * id);
            float t = (float)lrintf((xb[i] - d * q) * id * 256.f);
            t = t > 127.f ? 127.f : (t < -127.f ? -127.f : t);
            q1[b * QB + i] = (int8_t)q;
            q2[b * QB + i] = (int8_t)t;
        }
    }
}

/* Rows 4g..4g+3 of a packed matrix: w = group base, [nb][RG][QB] int8; ws = [nb][RG] scales.
   out[r] = sum_b ws[b][r] * s[b] / 256 * (256 * dot(w_r, q1_b) + dot(w_r, q2_b)). */
static inline void group_dot(const int8_t *w, const float *ws, const int8_t *q1, const int8_t *q2,
                             const float *s, int nb, float *out) {
    int b = 0;
#if defined(__ARM_FEATURE_DOTPROD)
    float32x4_t acc = vdupq_n_f32(0.f);
    for (; b < nb; b++) {
        const int8_t *wb = w + (size_t)b * RG * QB;
        int8x16_t a0 = vld1q_s8(q1 + b * QB), a1 = vld1q_s8(q1 + b * QB + 16);
        int8x16_t c0 = vld1q_s8(q2 + b * QB), c1 = vld1q_s8(q2 + b * QB + 16);
        int32x4_t t[RG];
        for (int r = 0; r < RG; r++) {
            int8x16_t w0 = vld1q_s8(wb + r * QB), w1 = vld1q_s8(wb + r * QB + 16);
            int32x4_t p = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, a0), w1, a1);
            int32x4_t q = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, c0), w1, c1);
            t[r] = vmlaq_n_s32(q, p, 256);
        }
        int32x4_t sum = vpaddq_s32(vpaddq_s32(t[0], t[1]), vpaddq_s32(t[2], t[3]));
        acc = vmlaq_f32(acc, vcvtq_f32_s32(sum), vmulq_n_f32(vld1q_f32(ws + b * RG), s[b] * (1.f / 256.f)));
    }
    vst1q_f32(out, acc);
#elif defined(__AVX2__)
    __m256 acc[RG];
    for (int r = 0; r < RG; r++) acc[r] = _mm256_setzero_ps();
    const __m256i ones = _mm256_set1_epi16(1);
    for (; b < nb; b++) {
        const int8_t *wb = w + (size_t)b * RG * QB;
        __m256i u = _mm256_loadu_si256((const __m256i *)(q1 + b * QB));
        __m256i v = _mm256_loadu_si256((const __m256i *)(q2 + b * QB));
        for (int r = 0; r < RG; r++) {
            __m256i x = _mm256_loadu_si256((const __m256i *)(wb + r * QB));
            __m256i ax = _mm256_sign_epi8(x, x);
            __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(u, x)), ones);
            __m256i q = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(v, x)), ones);
            __m256i t = _mm256_add_epi32(_mm256_slli_epi32(p, 8), q);
            acc[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(t), _mm256_set1_ps(ws[b * RG + r] * s[b] * (1.f / 256.f)), acc[r]);
        }
    }
    for (int r = 0; r < RG; r++) {
        __m128 h = _mm_add_ps(_mm256_castps256_ps128(acc[r]), _mm256_extractf128_ps(acc[r], 1));
        h = _mm_add_ps(h, _mm_movehl_ps(h, h));
        h = _mm_add_ss(h, _mm_movehdup_ps(h));
        out[r] = _mm_cvtss_f32(h);
    }
#else
    for (int r = 0; r < RG; r++) out[r] = 0.f;
    for (; b < nb; b++) {
        const int8_t *wb = w + (size_t)b * RG * QB;
        for (int r = 0; r < RG; r++) {
            int32_t p = 0, q = 0;
            for (int i = 0; i < QB; i++) {
                p += (int32_t)wb[r * QB + i] * (int32_t)q1[b * QB + i];
                q += (int32_t)wb[r * QB + i] * (int32_t)q2[b * QB + i];
            }
            out[r] += ws[b * RG + r] * s[b] * (1.f / 256.f) * (float)(p * 256 + q);
        }
    }
#endif
}

/* Rows 4g..4g+3 of a packed matrix against 4 activation rows: each weight block is loaded once
   for all 4. Row m does group_dot's arithmetic in group_dot's order, so its output is bit for bit
   group_dot's. qa: 4 rows of [q1 (K) | q2 (K)] at stride 2K; sa: 4 rows of nb scales; out: 4 rows
   of RG floats at stride ldo. */
static inline void group_dot4(const int8_t *w, const float *ws, const int8_t *qa, int K, const float *sa,
                              int nb, float *out, int ldo) {
#if defined(__ARM_FEATURE_DOTPROD)
    float32x4_t acc[4];
    for (int m = 0; m < 4; m++) acc[m] = vdupq_n_f32(0.f);
    for (int b = 0; b < nb; b++) {
        const int8_t *wb = w + (size_t)b * RG * QB;
        int8x16_t w0[RG], w1[RG];
        for (int r = 0; r < RG; r++) { w0[r] = vld1q_s8(wb + r * QB); w1[r] = vld1q_s8(wb + r * QB + 16); }
        float32x4_t wsv = vld1q_f32(ws + b * RG);
        for (int m = 0; m < 4; m++) {
            const int8_t *q1 = qa + (size_t)m * 2 * K + b * QB, *q2 = q1 + K;
            int8x16_t a0 = vld1q_s8(q1), a1 = vld1q_s8(q1 + 16);
            int8x16_t c0 = vld1q_s8(q2), c1 = vld1q_s8(q2 + 16);
            int32x4_t t[RG];
            for (int r = 0; r < RG; r++) {
                int32x4_t p = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0[r], a0), w1[r], a1);
                int32x4_t q = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0[r], c0), w1[r], c1);
                t[r] = vmlaq_n_s32(q, p, 256);
            }
            int32x4_t sum = vpaddq_s32(vpaddq_s32(t[0], t[1]), vpaddq_s32(t[2], t[3]));
            acc[m] = vmlaq_f32(acc[m], vcvtq_f32_s32(sum), vmulq_n_f32(wsv, sa[(size_t)m * nb + b] * (1.f / 256.f)));
        }
    }
    for (int m = 0; m < 4; m++) vst1q_f32(out + (size_t)m * ldo, acc[m]);
#elif defined(__AVX2__)
    __m256 acc[4][RG];
    for (int m = 0; m < 4; m++)
        for (int r = 0; r < RG; r++) acc[m][r] = _mm256_setzero_ps();
    const __m256i ones = _mm256_set1_epi16(1);
    for (int b = 0; b < nb; b++) {
        const int8_t *wb = w + (size_t)b * RG * QB;
        for (int r = 0; r < RG; r++) {
            __m256i x = _mm256_loadu_si256((const __m256i *)(wb + r * QB));
            __m256i ax = _mm256_sign_epi8(x, x);
            for (int m = 0; m < 4; m++) {
                const int8_t *q1 = qa + (size_t)m * 2 * K + b * QB;
                __m256i u = _mm256_loadu_si256((const __m256i *)q1);
                __m256i v = _mm256_loadu_si256((const __m256i *)(q1 + K));
                __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(u, x)), ones);
                __m256i q = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(v, x)), ones);
                __m256i t = _mm256_add_epi32(_mm256_slli_epi32(p, 8), q);
                acc[m][r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(t),
                                            _mm256_set1_ps(ws[b * RG + r] * sa[(size_t)m * nb + b] * (1.f / 256.f)), acc[m][r]);
            }
        }
    }
    for (int m = 0; m < 4; m++)
        for (int r = 0; r < RG; r++) {
            __m128 h = _mm_add_ps(_mm256_castps256_ps128(acc[m][r]), _mm256_extractf128_ps(acc[m][r], 1));
            h = _mm_add_ps(h, _mm_movehl_ps(h, h));
            h = _mm_add_ss(h, _mm_movehdup_ps(h));
            out[(size_t)m * ldo + r] = _mm_cvtss_f32(h);
        }
#else
    for (int m = 0; m < 4; m++) {
        const int8_t *q1 = qa + (size_t)m * 2 * K;
        group_dot(w, ws, q1, q1 + K, sa + (size_t)m * nb, nb, out + (size_t)m * ldo);
    }
#endif
}

/* -- a persistent worker pool ---------------------------------------------------------------------
   parallel_for(fn, ctx, n, t) runs fn(ctx, 0..n-1) on the calling thread and up to t-1 pool workers.
   Workers are started once, on first need, and sleep on a condition variable between calls. Before
   sleeping they stay awake for BQ_SPIN_US (default 500 us): a decode step makes a few hundred calls
   with a little Python between them, and a worker woken through the condition variable costs the
   caller a futex call each (profiled on Graviton: waking took 3x the matmul time of a decode GEMV).
   The first SPIN_PURE_US of that only polls; after it a worker polls between sched_yield()s, so a
   thread that wants its core (torch's own OpenMP workers) gets it. Several threads may call at once:
   each call takes whatever workers are free, and the caller itself claims chunks until none are
   left, so a call never waits for a worker and never puts more than t threads on its work. */

#define MAX_THREADS 64
#define SPIN_PURE_US 30
static long P_spin_us = 500;             /* BQ_SPIN_US, read when the library loads */

__attribute__((constructor)) static void read_spin_us(void) {
    const char *e = getenv("BQ_SPIN_US");
    if (!e) return;
    long v = atol(e);
    P_spin_us = v < 0 ? 0 : v > 1000000 ? 1000000 : v;      /* 0..1 s */
}

static inline long now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000000L + ts.tv_nsec / 1000;
}

typedef void (*chunk_fn)(void *ctx, int c);
typedef struct task {
    chunk_fn fn; void *ctx; int n;
    atomic_int next, done, active;
    int want, taken;                         /* helpers wanted / joined (under P_mu) */
    struct task *link;
} task_t;

static pthread_mutex_t P_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t P_cv = PTHREAD_COND_INITIALIZER;
static task_t *P_head;
static int P_workers, P_sleeping;
static atomic_int P_gen;

static inline void cpu_relax(void) {
#if defined(__aarch64__) || defined(__arm__)
    __asm__ __volatile__("yield");
#elif defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#endif
}

static void run_chunks(task_t *t) {
    int c;
    while ((c = atomic_fetch_add_explicit(&t->next, 1, memory_order_relaxed)) < t->n) {
        t->fn(t->ctx, c);
        atomic_fetch_add_explicit(&t->done, 1, memory_order_release);
    }
}

/* P_mu held: join the first queued task that still wants a helper and has chunks left. */
static task_t *take(void) {
    while (P_head) {
        task_t *t = P_head;
        if (t->taken >= t->want || atomic_load_explicit(&t->next, memory_order_relaxed) >= t->n) {
            P_head = t->link;
            continue;
        }
        t->taken++;
        atomic_fetch_add_explicit(&t->active, 1, memory_order_relaxed);
        if (t->taken >= t->want) P_head = t->link;
        return t;
    }
    return NULL;
}

static void *worker(void *arg) {
    (void)arg;
    pthread_mutex_lock(&P_mu);
    for (;;) {
        task_t *t = take();
        if (t) {
            pthread_mutex_unlock(&P_mu);
            run_chunks(t);
            atomic_fetch_sub_explicit(&t->active, 1, memory_order_release);
            pthread_mutex_lock(&P_mu);
            continue;
        }
        int g = atomic_load_explicit(&P_gen, memory_order_relaxed);
        pthread_mutex_unlock(&P_mu);
        long t0 = now_us();
        for (int i = 1; atomic_load_explicit(&P_gen, memory_order_relaxed) == g; i++) {
            if (i & 63) { cpu_relax(); continue; }      /* every 64th poll reads the clock instead */
            long dt = now_us() - t0;
            if (dt >= P_spin_us) break;
            if (dt >= SPIN_PURE_US) sched_yield();
        }
        pthread_mutex_lock(&P_mu);
        if (!P_head && atomic_load_explicit(&P_gen, memory_order_relaxed) == g) {
            P_sleeping++;
            pthread_cond_wait(&P_cv, &P_mu);
            P_sleeping--;
        }
    }
    return NULL;
}

int bq_pool_workers(void) {
    pthread_mutex_lock(&P_mu);
    int n = P_workers;
    pthread_mutex_unlock(&P_mu);
    return n;
}

static void parallel_for(chunk_fn fn, void *ctx, int n, int nthreads) {
    if (nthreads > MAX_THREADS) nthreads = MAX_THREADS;
    if (nthreads > n) nthreads = n;
    if (nthreads <= 1) {
        for (int c = 0; c < n; c++) fn(ctx, c);
        return;
    }
    task_t t;
    t.fn = fn; t.ctx = ctx; t.n = n; t.want = nthreads - 1; t.taken = 0; t.link = NULL;
    atomic_init(&t.next, 0); atomic_init(&t.done, 0); atomic_init(&t.active, 0);
    pthread_mutex_lock(&P_mu);
    while (P_workers < t.want) {                 /* start workers on first need; a failure just means fewer */
        pthread_t th;
        pthread_attr_t at;
        pthread_attr_init(&at);
        pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED);
        int ok = pthread_create(&th, &at, worker, NULL) == 0;
        pthread_attr_destroy(&at);
        if (!ok) break;
        P_workers++;
    }
    task_t **tail = &P_head;
    while (*tail) tail = &(*tail)->link;
    *tail = &t;
    atomic_fetch_add_explicit(&P_gen, 1, memory_order_relaxed);
    int wake = t.want < P_sleeping ? t.want : P_sleeping;
    pthread_mutex_unlock(&P_mu);
    /* wake after unlocking (a woken worker would only block on P_mu); spinning workers need none */
    if (wake == 1) pthread_cond_signal(&P_cv);
    else if (wake > 1) pthread_cond_broadcast(&P_cv);
    run_chunks(&t);
    pthread_mutex_lock(&P_mu);
    for (task_t **p = &P_head; *p; p = &(*p)->link)      /* no helper joins after this */
        if (*p == &t) { *p = t.link; break; }
    pthread_mutex_unlock(&P_mu);
    for (long i = 0; atomic_load_explicit(&t.done, memory_order_acquire) < n ||
                     atomic_load_explicit(&t.active, memory_order_acquire) > 0; i++) {
        if ((i & 1023) == 1023) sched_yield();       /* a helper was descheduled mid-chunk */
        else cpu_relax();
    }
}

/* -- matrix products ------------------------------------------------------------------------------ */

#define PAR_MIN_MACS (1L << 20)  /* below this, waking workers costs more than it saves */
#define RB 64                    /* activation rows per pass (bounds the scratch) */

static int threads_for(long macs, int nthreads) { return macs < PAR_MIN_MACS ? 1 : nthreads; }

typedef struct {                 /* y[M, N] (row stride ldy) = packed W[N, K] . quantized rows */
    const int8_t *w; const float *ws; int N, K; const int8_t *qa; const float *sa; int M; float *y; int ldy; int gper;
} mm_t;

static void mm_chunk(void *p, int c) {
    const mm_t *a = (const mm_t *)p;
    int G = a->N / RG, nb = a->K / QB, K = a->K;
    int g0 = c * a->gper, g1 = g0 + a->gper < G ? g0 + a->gper : G;
    for (int g = g0; g < g1; g++) {
        const int8_t *wg = a->w + (size_t)g * RG * K;
        const float *wsg = a->ws + (size_t)g * nb * RG;
        int m = 0;
        for (; m + 4 <= a->M; m += 4)
            group_dot4(wg, wsg, a->qa + (size_t)m * 2 * K, K, a->sa + (size_t)m * nb, nb,
                       a->y + (size_t)m * a->ldy + g * RG, a->ldy);
        for (; m < a->M; m++) {
            const int8_t *q1 = a->qa + (size_t)m * 2 * K;
            group_dot(wg, wsg, q1, q1 + K, a->sa + (size_t)m * nb, nb, a->y + (size_t)m * a->ldy + g * RG);
        }
    }
}

static void matmul(const int8_t *w, const float *ws, int N, int K, const int8_t *qa, const float *sa, int M,
                   float *y, int ldy, int nthreads) {
    int G = N / RG;
    nthreads = threads_for((long)N * K * M, nthreads);
    if (nthreads > G) nthreads = G;
    int chunks = nthreads <= 1 ? 1 : nthreads * 4;
    if (chunks > G) chunks = G;
    mm_t a = {w, ws, N, K, qa, sa, M, y, ldy, (G + chunks - 1) / chunks};
    parallel_for(mm_chunk, &a, (G + a.gper - 1) / a.gper, nthreads);
}

typedef struct {                 /* quantize rows x[m * ldx .. + K] (SiLU-gated first when silu) */
    float *x; int ldx, K, M, rper, silu; int8_t *q; float *s;
} qr_t;

static void qr_chunk(void *p, int c) {
    const qr_t *a = (const qr_t *)p;
    int m1 = (c + 1) * a->rper < a->M ? (c + 1) * a->rper : a->M, nb = a->K / QB;
    for (int m = c * a->rper; m < m1; m++) {
        float *xr = a->x + (size_t)m * a->ldx;
        if (a->silu)                              /* h = [gate | up]: h[i] = silu(gate[i]) * up[i] */
            for (int i = 0; i < a->K; i++) { float g = xr[i]; xr[i] = g / (1.f + expf(-g)) * xr[a->K + i]; }
        quant_row(xr, a->K, a->q + (size_t)m * 2 * a->K, a->q + (size_t)m * 2 * a->K + a->K, a->s + (size_t)m * nb);
    }
}

static void quant_rows(float *x, int ldx, int K, int M, int silu, int8_t *q, float *s, int nthreads) {
    nthreads = threads_for((long)K * M * 64, nthreads);
    if (nthreads > M) nthreads = M;
    int chunks = nthreads <= 1 ? 1 : nthreads * 2;
    if (chunks > M) chunks = M;
    qr_t a = {x, ldx, K, M, (M + chunks - 1) / chunks, silu, q, s};
    parallel_for(qr_chunk, &a, (M + a.rper - 1) / a.rper, nthreads);
}

/* y[M,N] = x[M,K] @ W^T for packed W (N a multiple of RG, K of QB). 0, or -1 out of memory. */
int bq_linear(const int8_t *w, const float *ws, int N, int K, const float *x, int M, float *y, int nthreads) {
    int rb = M < RB ? M : RB;
    int8_t *q = (int8_t *)malloc(2 * (size_t)K * rb);
    float *s = (float *)malloc(sizeof(float) * (size_t)(K / QB) * rb + sizeof(float));
    if (!q || !s) { free(q); free(s); return -1; }
    for (int m0 = 0; m0 < M; m0 += rb) {
        int mc = M - m0 < rb ? M - m0 : rb;
        quant_rows((float *)x + (size_t)m0 * K, K, K, mc, 0, q, s, nthreads);   /* silu 0: x is only read */
        matmul(w, ws, N, K, q, s, mc, y + (size_t)m0 * N, N, nthreads);
    }
    free(q); free(s);
    return 0;
}

/* SwiGLU expert: packed gu [2F,H] (gate rows, then up rows) and d [H,F]; x [M,H] -> y [M,H]. */
int bq_swiglu(const int8_t *gu, const float *gus, const int8_t *d, const float *ds, int H, int F,
              const float *x, int M, float *y, int nthreads) {
    int K = H > F ? H : F, rb = M < RB ? M : RB;
    int8_t *q = (int8_t *)malloc(2 * (size_t)K * rb);
    float *s = (float *)malloc(sizeof(float) * (size_t)(K / QB) * rb + sizeof(float));
    float *h = (float *)malloc(sizeof(float) * 2 * (size_t)F * rb);
    if (!q || !s || !h) { free(q); free(s); free(h); return -1; }
    for (int m0 = 0; m0 < M; m0 += rb) {
        int mc = M - m0 < rb ? M - m0 : rb;
        quant_rows((float *)x + (size_t)m0 * H, H, H, mc, 0, q, s, nthreads);     /* silu 0: x is only read */
        matmul(gu, gus, 2 * F, H, q, s, mc, h, 2 * F, nthreads);
        quant_rows(h, 2 * F, F, mc, 1, q, s, nthreads);
        matmul(d, ds, H, F, q, s, mc, y + (size_t)m0 * H, H, nthreads);
    }
    free(q); free(s); free(h);
    return 0;
}

/* Packed Q8 [N, K] back to FP32 rows out[N, K]: w * scale, as qkern.dequantize computes it. */
typedef struct { const int8_t *w; const float *ws; int K; float *out; } dq_t;

static void dq_chunk(void *p, int g) {
    const dq_t *a = (const dq_t *)p;
    int nb = a->K / QB;
    for (int b = 0; b < nb; b++) {
        const int8_t *wb = a->w + ((size_t)g * nb + b) * RG * QB;
        const float *sb = a->ws + ((size_t)g * nb + b) * RG;
        for (int r = 0; r < RG; r++) {
            float *o = a->out + ((size_t)g * RG + r) * a->K + b * QB;
            const int8_t *wr = wb + r * QB;
#if defined(__ARM_NEON)
            for (int i = 0; i < QB; i += 16) {          /* int8 -> int32 -> float is exact; one rounding */
                int8x16_t v = vld1q_s8(wr + i);
                int16x8_t lo = vmovl_s8(vget_low_s8(v)), hi = vmovl_s8(vget_high_s8(v));
                vst1q_f32(o + i, vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))), sb[r]));
                vst1q_f32(o + i + 4, vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))), sb[r]));
                vst1q_f32(o + i + 8, vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))), sb[r]));
                vst1q_f32(o + i + 12, vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))), sb[r]));
            }
#elif defined(__AVX2__)
            __m256 sc = _mm256_set1_ps(sb[r]);
            for (int i = 0; i < QB; i += 8)
                _mm256_storeu_ps(o + i, _mm256_mul_ps(_mm256_cvtepi32_ps(
                    _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(wr + i)))), sc));
#else
            for (int i = 0; i < QB; i++) o[i] = (float)wr[i] * sb[r];
#endif
        }
    }
}

void bq_dequant(const int8_t *w, const float *ws, int N, int K, float *out, int nthreads) {
    dq_t a = {w, ws, K, out};
    parallel_for(dq_chunk, &a, N / RG, threads_for((long)N * K * 8, nthreads));
}
/* -- FP16 weights, FP32 arithmetic ---------------------------------------------------------------
   The expert files are FP16. These kernels read them as they are (2 bytes a weight) and widen each
   to FP32 before multiplying, so they lose nothing against the FP32 kernel but the order of the
   sums. Every output is one dot product summed in one fixed order (16 lanes, the lanes paired,
   then a scalar tail), whatever the rows or threads, so a many-row call is bit for bit its
   one-row calls. */

static inline float h2f(uint16_t h) {               /* IEEE half -> float, exactly */
    uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff, f;
    if (e == 0) {
        if (m == 0) f = s;
        else {                                         /* subnormal: normalize */
            e = 113;
            while (!(m & 0x400)) { m <<= 1; e--; }
            f = s | (e << 23) | ((m & 0x3ff) << 13);
        }
    } else if (e == 31) f = s | 0x7f800000 | (m << 13);
    else f = s | ((e + 112) << 23) | (m << 13);
    float r;
    memcpy(&r, &f, 4);
    return r;
}

/* out[m * ldo] = dot(w[0..K), x_m[0..K)) for MR rows x_m = x + m * ldx (MR 1 or 4). */
#define HK_DOT(MR)                                                                                   \
static inline void hdot##MR(const uint16_t *w, const float *x, int ldx, int K, float *out, int ldo) { \
    int k = 0;                                                                                       \
    float t[MR];                                                                                     \
    for (int m = 0; m < MR; m++) t[m] = 0.f;                                                         \
    HK_BODY(MR)                                                                                      \
    for (; k < K; k++) {                                                                             \
        float wk = h2f(w[k]);                                                                        \
        for (int m = 0; m < MR; m++) t[m] = fmaf(wk, x[(size_t)m * ldx + k], t[m]);                  \
    }                                                                                                \
    for (int m = 0; m < MR; m++) out[(size_t)m * ldo] = HK_SUM(m) + t[m];                            \
}

#if defined(__ARM_NEON) && defined(__aarch64__)
#define HK_BODY(MR)                                                                                  \
    float32x4_t a[MR][4];                                                                            \
    for (int m = 0; m < MR; m++) for (int j = 0; j < 4; j++) a[m][j] = vdupq_n_f32(0.f);             \
    for (; k + 16 <= K; k += 16) {                                                                   \
        float16x8_t h0 = vreinterpretq_f16_u16(vld1q_u16(w + k)), h1 = vreinterpretq_f16_u16(vld1q_u16(w + k + 8)); \
        float32x4_t w0 = vcvt_f32_f16(vget_low_f16(h0)), w1 = vcvt_high_f32_f16(h0);                 \
        float32x4_t w2 = vcvt_f32_f16(vget_low_f16(h1)), w3 = vcvt_high_f32_f16(h1);                 \
        for (int m = 0; m < MR; m++) {                                                               \
            const float *xm = x + (size_t)m * ldx + k;                                               \
            a[m][0] = vfmaq_f32(a[m][0], w0, vld1q_f32(xm));                                         \
            a[m][1] = vfmaq_f32(a[m][1], w1, vld1q_f32(xm + 4));                                     \
            a[m][2] = vfmaq_f32(a[m][2], w2, vld1q_f32(xm + 8));                                     \
            a[m][3] = vfmaq_f32(a[m][3], w3, vld1q_f32(xm + 12));                                    \
        }                                                                                            \
    }
#define HK_SUM(m) vaddvq_f32(vaddq_f32(vaddq_f32(a[m][0], a[m][1]), vaddq_f32(a[m][2], a[m][3])))
#define HK_ISA 4
#elif defined(__AVX2__) && defined(__F16C__) && defined(__FMA__)
#define HK_BODY(MR)                                                                                  \
    __m256 a[MR][2];                                                                                 \
    for (int m = 0; m < MR; m++) a[m][0] = a[m][1] = _mm256_setzero_ps();                            \
    for (; k + 16 <= K; k += 16) {                                                                   \
        __m256 w0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + k)));                      \
        __m256 w1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + k + 8)));                  \
        for (int m = 0; m < MR; m++) {                                                               \
            const float *xm = x + (size_t)m * ldx + k;                                               \
            a[m][0] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xm), a[m][0]);                             \
            a[m][1] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xm + 8), a[m][1]);                         \
        }                                                                                            \
    }
static inline float hk_hsum(__m256 v) {
    __m128 h = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    h = _mm_add_ps(h, _mm_movehl_ps(h, h));
    return _mm_cvtss_f32(_mm_add_ss(h, _mm_movehdup_ps(h)));
}
#define HK_SUM(m) hk_hsum(_mm256_add_ps(a[m][0], a[m][1]))
#define HK_ISA 8
#else
#define HK_BODY(MR)                                                                                  \
    float a[MR][16];                                                                                 \
    for (int m = 0; m < MR; m++) for (int j = 0; j < 16; j++) a[m][j] = 0.f;                         \
    for (; k + 16 <= K; k += 16)                                                                     \
        for (int j = 0; j < 16; j++) {                                                               \
            float wj = h2f(w[k + j]);                                                                \
            for (int m = 0; m < MR; m++) a[m][j] = fmaf(wj, x[(size_t)m * ldx + k + j], a[m][j]);    \
        }
static inline float hk_sum16(const float *a) {
    float s = 0.f;
    for (int j = 0; j < 16; j++) s += a[j];
    return s;
}
#define HK_SUM(m) hk_sum16(a[m])
#define HK_ISA 0
#endif

HK_DOT(1)
HK_DOT(4)

typedef struct { const uint16_t *w; int N, K; const float *x; int ldx, M; float *y; int ldy, nper; } hm_t;

static void hm_chunk(void *p, int c) {
    const hm_t *a = (const hm_t *)p;
    int n1 = (c + 1) * a->nper < a->N ? (c + 1) * a->nper : a->N;
    for (int n = c * a->nper; n < n1; n++) {
        const uint16_t *wn = a->w + (size_t)n * a->K;
        int m = 0;
        for (; m + 4 <= a->M; m += 4) hdot4(wn, a->x + (size_t)m * a->ldx, a->ldx, a->K, a->y + (size_t)m * a->ldy + n, a->ldy);
        for (; m < a->M; m++) hdot1(wn, a->x + (size_t)m * a->ldx, a->ldx, a->K, a->y + (size_t)m * a->ldy + n, a->ldy);
    }
}

/* y[M, N] (row stride ldy) = x[M, K] (row stride ldx) @ W^T, W [N, K] FP16 row-major. */
static void hmatmul(const uint16_t *w, int N, int K, const float *x, int ldx, int M, float *y, int ldy, int nthreads) {
    nthreads = threads_for((long)N * K * M, nthreads);
    if (nthreads > N) nthreads = N;
    int chunks = nthreads <= 1 ? 1 : nthreads * 4;
    if (chunks > N) chunks = N;
    hm_t a = {w, N, K, x, ldx, M, y, ldy, (N + chunks - 1) / chunks};
    parallel_for(hm_chunk, &a, (N + a.nper - 1) / a.nper, nthreads);
}

int hk_features(void) { return HK_ISA; }

void hk_linear(const uint16_t *w, int N, int K, const float *x, int M, float *y, int nthreads) {
    hmatmul(w, N, K, x, K, M, y, N, nthreads);
}

typedef struct { float *h; int F, ld, rper, M; } sg_t;

static void sg_chunk(void *p, int c) {
    const sg_t *a = (const sg_t *)p;
    int m1 = (c + 1) * a->rper < a->M ? (c + 1) * a->rper : a->M;
    for (int m = c * a->rper; m < m1; m++) {
        float *r = a->h + (size_t)m * a->ld;
        for (int i = 0; i < a->F; i++) { float g = r[i]; r[i] = g / (1.f + expf(-g)) * r[a->F + i]; }
    }
}

/* SwiGLU expert with FP16 weights: gu [2F, H] (gate rows, then up rows), d [H, F]; x [M, H] -> y [M, H]. */
int hk_swiglu(const uint16_t *gu, const uint16_t *d, int H, int F, const float *x, int M, float *y, int nthreads) {
    int rb = M < RB ? M : RB;
    float *h = (float *)malloc(sizeof(float) * 2 * (size_t)F * rb);
    if (!h) return -1;
    for (int m0 = 0; m0 < M; m0 += rb) {
        int mc = M - m0 < rb ? M - m0 : rb;
        hmatmul(gu, 2 * F, H, x + (size_t)m0 * H, H, mc, h, 2 * F, nthreads);
        int st = threads_for((long)F * mc * 64, nthreads), ch = st <= 1 ? 1 : (st * 2 < mc ? st * 2 : mc);
        sg_t g = {h, F, 2 * F, (mc + ch - 1) / ch, mc};
        parallel_for(sg_chunk, &g, (mc + g.rper - 1) / g.rper, st);
        hmatmul(d, H, F, h, 2 * F, mc, y + (size_t)m0 * H, H, nthreads);
    }
    free(h);
    return 0;
}

/* FP16 [n] -> FP32 [n], exactly. */
typedef struct { const uint16_t *w; float *out; long n, per; } hw_t;

static void hw_chunk(void *p, int c) {
    const hw_t *a = (const hw_t *)p;
    long i = c * a->per, i1 = i + a->per < a->n ? i + a->per : a->n;
#if defined(__ARM_NEON) && defined(__aarch64__)
    for (; i + 8 <= i1; i += 8) {
        float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(a->w + i));
        vst1q_f32(a->out + i, vcvt_f32_f16(vget_low_f16(h)));
        vst1q_f32(a->out + i + 4, vcvt_high_f32_f16(h));
    }
#elif defined(__AVX2__) && defined(__F16C__)
    for (; i + 8 <= i1; i += 8)
        _mm256_storeu_ps(a->out + i, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(a->w + i))));
#endif
    for (; i < i1; i++) a->out[i] = h2f(a->w[i]);
}

void hk_widen(const uint16_t *w, long n, float *out, int nthreads) {
    int t = threads_for(n * 8, nthreads), ch = t <= 1 ? 1 : t * 2;
    hw_t a = {w, out, n, (n + ch - 1) / ch};
    parallel_for(hw_chunk, &a, (int)((n + a.per - 1) / a.per), t);
}

"""


# -- quantization and packing (torch) ----------------------------------------------------------

def quantize(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[N, K] float (N a multiple of 4, K of 32) -> packed (int8 [N/4, K/32, 4, 32], FP32 [N/4, K/32, 4])."""
    n, k = w.shape
    if n % RG or k % QB:
        raise ValueError(f"quantize needs rows in multiples of {RG} and columns of {QB}, got {n}x{k}")
    b = w.detach().float().reshape(n, k // QB, QB)
    s = b.abs().amax(-1) / 127.0
    q = torch.round(b / torch.where(s > 0, s, 1.0).unsqueeze(-1)).clamp_(-127, 127).to(torch.int8)
    q = q.reshape(n // RG, RG, k // QB, QB).permute(0, 2, 1, 3).contiguous()
    return q, s.reshape(n // RG, RG, k // QB).permute(0, 2, 1).contiguous()


def dequantize(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Packed Q8 back to an [N, K] FP32 matrix."""
    g, nb, rg, qb = q.shape
    w = q.float() * s.unsqueeze(-1)                                  # [G, nb, RG, QB]
    return w.permute(0, 2, 1, 3).reshape(g * rg, nb * qb)


def _round_blocks(b: torch.Tensor):
    s = b.abs().amax(-1, keepdim=True) / 127.0
    inv = torch.where(s > 0, 1.0 / torch.where(s > 0, s, 1.0), 0.0)      # x * (1/s), as the C code does
    return torch.round(b * inv), s, inv


def _quant_rows(x: torch.Tensor) -> torch.Tensor:
    """What the C kernel does to an activation row: s * (q1 + q2/256) per 32-block."""
    m, k = x.shape
    b = x.reshape(m, k // QB, QB)
    q1, s, inv = _round_blocks(b)
    q2 = torch.round((b - s * q1) * inv * 256.0).clamp_(-127, 127)
    return ((q1 + q2 / 256.0) * s).reshape(m, k)


# -- the native library -----------------------------------------------------------------------

_LIB: ctypes.CDLL | None = None
_TRIED = False
_LOCK = threading.Lock()
STATUS = "not built"


def _cpu_id() -> str:
    """Enough to tell CPUs apart, so a library built with -mcpu=native is never loaded on another."""
    parts = [platform.system(), platform.machine()]
    try:
        if platform.system() == "Darwin":
            parts.append(subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                        text=True, timeout=5).stdout.strip())
        elif os.path.exists("/proc/cpuinfo"):
            with open("/proc/cpuinfo") as f:
                parts += sorted({ln.strip() for ln in f if ln.split(":")[0].strip().lower() in
                                 ("model name", "cpu part", "cpu implementer", "flags", "features")})
    except (OSError, subprocess.SubprocessError):
        pass
    return "|".join(parts)


def _flag_sets() -> list[list[str]]:
    m = platform.machine().lower()
    if m in ("arm64", "aarch64"):
        return [["-mcpu=native"], ["-march=armv8.2-a+dotprod"], []]
    if m in ("x86_64", "amd64"):
        return [["-march=native"], ["-mavx2", "-mfma", "-mf16c"], []]
    return [["-march=native"], []]


def _cache_dir() -> str:
    d = os.environ.get("BRAHMA_KERNEL_CACHE") or os.path.join(os.path.expanduser("~"), ".brahma", "cache", "kernels")
    os.makedirs(d, mode=0o700, exist_ok=True)
    return d


def _bind(lib: ctypes.CDLL) -> ctypes.CDLL:
    p, i = ctypes.c_void_p, ctypes.c_int
    lib.bq_linear.argtypes = [p, p, i, i, p, i, p, i]
    lib.bq_linear.restype = i
    lib.bq_swiglu.argtypes = [p, p, p, p, i, i, p, i, p, i]
    lib.bq_swiglu.restype = i
    lib.bq_dequant.argtypes = [p, p, i, i, p, i]
    lib.bq_dequant.restype = None
    lib.bq_pool_workers.restype = i
    lib.hk_swiglu.argtypes = [p, p, i, i, p, i, p, i]
    lib.hk_swiglu.restype = i
    lib.hk_linear.argtypes = [p, i, i, p, i, p, i]
    lib.hk_linear.restype = None
    lib.hk_widen.argtypes = [p, ctypes.c_long, p, i]
    lib.hk_widen.restype = None
    lib.hk_features.restype = i
    lib.bq_features.restype = i
    return lib


def _self_test(lib: ctypes.CDLL) -> bool:
    """The compiled kernel against the torch reference of the same quantization, on 1 and 3 threads;
    and a many-row call (4-row blocks, a remainder, a second pass of RB rows) bit for bit the
    one-row calls, on 1 and 3 threads."""
    g = torch.Generator().manual_seed(1)
    w = torch.randn(36, 96, generator=g)
    x = torch.randn(3, 96, generator=g) * 3
    q, s = quantize(w)
    y = torch.empty(3, 36)
    ref = _quant_rows(x) @ dequantize(q, s).T
    for nt in (1, 3):
        if lib.bq_linear(q.data_ptr(), s.data_ptr(), 36, 96, x.data_ptr(), 3, y.data_ptr(), nt) != 0:
            return False
        if not torch.allclose(y, ref, rtol=1e-4, atol=1e-4):
            return False
    w = torch.randn(256, 512, generator=g)
    x = torch.randn(70, 512, generator=g)
    q, s = quantize(w)
    one = torch.empty(70, 256)
    for m in range(70):
        lib.bq_linear(q.data_ptr(), s.data_ptr(), 256, 512, x[m].data_ptr(), 1, one[m].data_ptr(), 1)
    deq = torch.empty(256, 512)
    lib.bq_dequant(q.data_ptr(), s.data_ptr(), 256, 512, deq.data_ptr(), 3)
    if not torch.equal(deq, dequantize(q, s)):
        return False
    for nt in (1, 3):
        y = torch.empty(70, 256)
        if lib.bq_linear(q.data_ptr(), s.data_ptr(), 256, 512, x.data_ptr(), 70, y.data_ptr(), nt) != 0:
            return False
        if not torch.equal(y, one):
            return False
    # FP16 weights: close to the FP32 product, a many-row call bit for bit its one-row calls, and the
    # widening exact. K = 100 leaves a tail past the 16-wide steps.
    w = torch.randn(36, 100, generator=g).half()
    x = torch.randn(9, 100, generator=g)
    ref = x @ w.float().T
    one = torch.empty(9, 36)
    for m in range(9):
        lib.hk_linear(w.data_ptr(), 36, 100, x[m].data_ptr(), 1, one[m].data_ptr(), 1)
    if not torch.allclose(one, ref, rtol=1e-5, atol=1e-5):
        return False
    for nt in (1, 3):
        y = torch.empty(9, 36)
        lib.hk_linear(w.data_ptr(), 36, 100, x.data_ptr(), 9, y.data_ptr(), nt)
        if not torch.equal(y, one):
            return False
    wide = torch.empty(36 * 100)
    lib.hk_widen(w.data_ptr(), 36 * 100, wide.data_ptr(), 3)
    return torch.equal(wide.view(36, 100), w.float())


def lib() -> ctypes.CDLL | None:
    """The compiled kernel library for this host, built on first use; None if it can't be."""
    global _LIB, _TRIED, STATUS
    if _TRIED:
        return _LIB
    with _LOCK:
        if _TRIED:
            return _LIB
        _TRIED = True
        if os.environ.get("BRAHMA_NATIVE_KERNELS", "1") == "0":
            STATUS = "disabled (BRAHMA_NATIVE_KERNELS=0)"
            return None
        if sys.platform == "win32":                  # the C source and its build line are POSIX (pthreads, -fPIC, .so)
            STATUS = "C library not built on Windows (INT8 runs in the Rust kernels)"
            log.debug("INT8 C kernels: not built on Windows; INT8 runs in the Rust kernels (brahma._native), or the torch fallback without them")
            return None
        cc = os.environ.get("CC") or shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
        if not cc:
            STATUS = "no C compiler"
            log.debug("INT8 C kernels: no C compiler; INT8 runs in the Rust kernels (brahma._native), "
                      "or the torch fallback without them")
            return None
        try:
            d = _cache_dir()
        except OSError as e:
            STATUS = f"no cache dir: {e}"
            return None
        cpu = _cpu_id()
        for flags in _flag_sets():
            key = hashlib.sha256("\0".join([_SRC, cc, *flags, cpu]).encode()).hexdigest()[:20]
            so = os.path.join(d, f"bq-{key}.so")
            if not os.path.exists(so):
                fd, src = tempfile.mkstemp(suffix=".c", dir=d)
                tmp = src[:-2] + ".so.tmp"
                try:
                    with os.fdopen(fd, "w") as f:
                        f.write(_SRC)
                    r = subprocess.run([cc, "-O3", "-shared", "-fPIC", *flags, "-o", tmp, src, "-lm", "-lpthread"],
                                       capture_output=True, text=True, timeout=120)
                    if r.returncode != 0:
                        log.debug("INT8 kernel build failed with %s: %s", flags, r.stderr[-400:])
                        continue
                    os.replace(tmp, so)              # atomic: a concurrent node sees all of it or none
                except (OSError, subprocess.SubprocessError) as e:
                    log.debug("INT8 kernel build failed with %s: %s", flags, e)
                    continue
                finally:
                    for p in (src, tmp):
                        try:
                            os.remove(p)
                        except OSError:
                            pass
            try:
                cand = _bind(ctypes.CDLL(so))
            except OSError as e:
                log.debug("INT8 kernel %s did not load: %s", so, e)
                continue
            if not _self_test(cand):
                log.warning("INT8 kernel built with %s failed its self-test; not used", flags or "no flags")
                continue
            feats = cand.bq_features()
            isa = "+".join(n for b, n in ((1, "neon-dotprod"), (2, "avx2")) if feats & b) or "scalar C"
            isa += {4: ", fp16 neon", 8: ", fp16 f16c"}.get(cand.hk_features(), ", fp16 scalar C")
            STATUS = f"native ({isa}, {' '.join(flags) or 'default flags'})"
            log.info("INT8 kernels: %s", STATUS)
            _LIB = cand
            return _LIB
        STATUS = "build failed"
        log.debug("INT8 C kernels: build failed; INT8 runs in the Rust kernels (brahma._native), "
                  "or the torch fallback without them")
        return None


_TLS = threading.local()


class use_threads:
    """`with qkern.use_threads(n):` native calls made on this thread use n threads: this one and up
    to n - 1 workers of the kernel's pool. Outside it they use torch.get_num_threads()."""

    def __init__(self, n: int):
        self.n, self.prev = max(1, int(n)), None

    def __enter__(self):
        self.prev = getattr(_TLS, "n", None)
        _TLS.n = self.n
        return self

    def __exit__(self, *exc) -> None:
        _TLS.n = self.prev


def _threads() -> int:
    n = getattr(_TLS, "n", None)
    return n if n is not None else max(1, torch.get_num_threads())


# Above gemm_rows() rows, an expert call dequantizes its weights to FP32 and runs BLAS matmuls. The
# integer kernel's time grows with rows over threads; the dequantize-and-GEMM path is mostly the
# dequantize, nearly flat in rows. On an M4 Max (bench/expert_rows.py, Granite and Qwen experts)
# they cross near 10-16 rows on one thread, 24-40 on four and 40-64 on eight: about 16 x sqrt(threads).
GEMM_ROWS = int(os.environ.get("BRAHMA_Q8_GEMM_ROWS", "16"))


def gemm_rows(threads: int) -> int:
    return int(GEMM_ROWS * max(1, threads) ** 0.5)


# The thread count that picks an expert call's kernel by its rows (gemm_rows() here, and
# kernels.native_rows_max() for the Rust kernels), read once. torch's own count is per OS thread
# (OpenMP): a pool worker keeps the count it started with, and use_threads sets one thread's. Read per call, an item's kernel, so
# its bits, followed the thread that ran it, and so what shared its batch (serial or on the pool).
CUT_THREADS = max(1, torch.get_num_threads())

_SCRATCH: list[torch.Tensor] = []                 # FP32 buffers for dequantized weights, reused
_SCRATCH_LOCK = threading.Lock()
_SCRATCH_KEEP = 2                                 # buffers kept between calls (each the largest matrix)


def _take_scratch(n: int) -> torch.Tensor:
    """A reused FP32 buffer of at least n elements (a fresh multi-MB one page-faults on every call)."""
    with _SCRATCH_LOCK:
        fit = [b for b in _SCRATCH if b.numel() >= n]
        if fit:
            b = min(fit, key=torch.Tensor.numel)
            _SCRATCH[:] = [t for t in _SCRATCH if t is not b]     # list.remove would compare tensors with ==
            return b
    return torch.empty(n)


def _give_scratch(b: torch.Tensor) -> None:
    with _SCRATCH_LOCK:
        _SCRATCH.append(b)
        _SCRATCH.sort(key=torch.Tensor.numel, reverse=True)
        del _SCRATCH[_SCRATCH_KEEP:]


def _dequant_into(q: torch.Tensor, s: torch.Tensor, L, buf: torch.Tensor) -> torch.Tensor:
    g, nb, rg, qb = q.shape
    out = buf[: g * rg * nb * qb].view(g * rg, nb * qb)
    L.bq_dequant(q.data_ptr(), s.data_ptr(), g * rg, nb * qb, out.data_ptr(), _threads())
    return out


class QLinear:
    """y = x @ W^T (+ bias) with W stored as packed Q8 blocks. FP32 in, FP32 out. Any shape:
    rows are padded to a multiple of 4 and columns to whole blocks with zeros."""

    __slots__ = ("q", "s", "bias", "n", "k", "np", "kp")

    def __init__(self, w: torch.Tensor, bias: torch.Tensor | None = None):
        self.n, self.k = int(w.shape[0]), int(w.shape[1])
        self.np, self.kp = -(-self.n // RG) * RG, -(-self.k // QB) * QB
        w = w.detach().float()
        if (self.np, self.kp) != (self.n, self.k):
            w = F.pad(w, (0, self.kp - self.k, 0, self.np - self.n))
        self.q, self.s = quantize(w)
        self.bias = None if bias is None else bias.detach().float()

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        x = x.reshape(-1, self.k).float()
        if self.kp != self.k:
            x = F.pad(x, (0, self.kp - self.k))
        x = x.contiguous()
        L = lib()
        if L is not None:
            y = torch.empty(x.shape[0], self.np)
            if L.bq_linear(self.q.data_ptr(), self.s.data_ptr(), self.np, self.kp, x.data_ptr(), x.shape[0],
                           y.data_ptr(), _threads()) != 0:
                raise MemoryError("bq_linear")
        else:
            y = _quant_rows(x) @ dequantize(self.q, self.s).T
        if self.np != self.n:
            y = y[:, : self.n]
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(*shape[:-1], self.n)

    @property
    def nbytes(self) -> int:
        return self.q.numel() + self.s.numel() * 4


def glu(h: torch.Tensor, ffn: int, limit: float = 0.0, act: str = "swiglu") -> torch.Tensor:
    """Gate-activation * up of [n, 2F] gate-then-up rows.
    
    act="swiglu" (default): SiLU(gate) * up with optional clamping (DeepSeek-V4's swiglu_limit).
    act="situ": 4*tanh(g/4)*sigmoid(g) * 25*tanh(u/25), preserving dtype.
    
    Raises ValueError for unsupported activation names.
    """
    if act not in ("swiglu", "situ"):
        raise ValueError(f"Unsupported activation '{act}'; must be 'swiglu' or 'situ'")
    
    g, u = h[:, :ffn], h[:, ffn:]
    
    if act == "swiglu":
        if limit > 0:
            g, u = g.clamp(max=limit), u.clamp(-limit, limit)
        return F.silu(g) * u
    else:  # act == "situ"
        if limit > 0:
            g = g.clamp(max=limit)
            u = u.clamp(-limit, limit)
        return 4 * torch.tanh(g / 4) * torch.sigmoid(g) * 25 * torch.tanh(u / 25)


def swiglu(gu_q, gu_s, d_q, d_s, ffn: int, x: torch.Tensor, exact_rows: bool = False,
           limit: float = 0.0) -> torch.Tensor:
    """Packed Q8 SwiGLU expert: [n, H] FP32 in, [n, H] FP32 out. Up to gemm_rows() rows, or any number
    with `exact_rows`, run the native integer kernel, whose row i is bit for bit the one-row call's
    (ExpertKernel.rows relies on it); more rows go through an FP32 GEMM of the dequantized weights
    with unquantized activations (a little closer to FP32 than the kernel, not bit for bit it).
    The native kernel has no SwiGLU clamp: with `limit` > 0 its rows take its arithmetic in torch
    (quantized activations, as without the library)."""
    hidden = int(d_q.shape[0]) * RG
    x = x.float().contiguous()
    L = lib()
    few = exact_rows or x.shape[0] <= gemm_rows(CUT_THREADS)
    if limit > 0 and (L is None or few):
        h = _quant_rows(x) @ dequantize(gu_q, gu_s).T
        return _quant_rows(glu(h, ffn, limit)) @ dequantize(d_q, d_s).T
    if L is not None and few:
        y = torch.empty(x.shape[0], hidden)
        if L.bq_swiglu(gu_q.data_ptr(), gu_s.data_ptr(), d_q.data_ptr(), d_s.data_ptr(), hidden, ffn,
                       x.data_ptr(), x.shape[0], y.data_ptr(), _threads()) != 0:
            raise MemoryError("bq_swiglu")
        return y
    if L is None:                                 # no native kernel: the same numbers, slowly
        h = _quant_rows(x) @ dequantize(gu_q, gu_s).T
        return _quant_rows(F.silu(h[:, :ffn]) * h[:, ffn:]) @ dequantize(d_q, d_s).T
    buf = _take_scratch(max(gu_q.numel(), d_q.numel()))
    try:                                          # Q8 weights, FP32 activations
        h = F.linear(x, _dequant_into(gu_q, gu_s, L, buf))
        return F.linear(glu(h, ffn, limit), _dequant_into(d_q, d_s, L, buf))
    finally:
        _give_scratch(buf)


def swiglu_f16(gu: torch.Tensor, d: torch.Tensor, ffn: int, x: torch.Tensor, exact_rows: bool = False,
               limit: float = 0.0) -> torch.Tensor:
    """SwiGLU expert with FP16 weights, FP32 arithmetic: gu [2F, H] (gate rows, then up rows) and
    d [H, F], FP16 row-major; [n, H] FP32 in and out. Needs the native library (lib()). Up to
    gemm_rows() rows, or any number with `exact_rows`, the native kernel reads the FP16 weights as
    they are, and row i is bit for bit the one-row call's; more rows widen the weights to FP32 and
    run BLAS matmuls (the FP32 kernel's product, summed in another order). The native kernel has no
    SwiGLU clamp: with `limit` > 0 every call takes the widened path (ExpertKernel.rows checks
    whether its rows are still each the one-row call's)."""
    L = lib()
    hidden = int(d.shape[0])
    x = x.float().contiguous()
    if limit <= 0 and (exact_rows or x.shape[0] <= gemm_rows(CUT_THREADS)):
        y = torch.empty(x.shape[0], hidden)
        if L.hk_swiglu(gu.data_ptr(), d.data_ptr(), hidden, ffn, x.data_ptr(), x.shape[0], y.data_ptr(),
                       _threads()) != 0:
            raise MemoryError("hk_swiglu")
        return y
    buf = _take_scratch(max(gu.numel(), d.numel()))
    try:
        wgu = buf[: gu.numel()].view(gu.shape)
        L.hk_widen(gu.data_ptr(), gu.numel(), wgu.data_ptr(), _threads())
        h = F.linear(x, wgu)
        wd = buf[: d.numel()].view(d.shape)
        L.hk_widen(d.data_ptr(), d.numel(), wd.data_ptr(), _threads())
        return F.linear(glu(h, ffn, limit), wd)
    finally:
        _give_scratch(buf)
