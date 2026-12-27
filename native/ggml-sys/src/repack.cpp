// SPDX-License-Identifier: AGPL-3.0-only
// Weight repacking for ggml's interleaved CPU kernels (ggml-cpu/repack.cpp keeps its packers
// static). make_q4_Kx8 and make_q8_0x4 follow ggml's make_block_q4_Kx8 and make_block_q8_0x4
// (ggml, MIT, see ggml/LICENSE) so the bytes match what ggml's own gemv/gemm kernels read.
#include "repack.h"
#include "ggml-cpu.h"

#include <cstring>

// il: bytes per interleave block, 8 for the 8x8 kernels and 4 for the 8x4 ones (the scales are laid
// out the same for both).
static block_q4_Kx8 make_q4_Kx8(const block_q4_K * in, int il) {
    block_q4_Kx8 out;
    for (int i = 0; i < 8; i++) {
        out.d[i] = in[i].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.d;
        out.dmin[i] = in[i].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.dmin;
    }
    for (int i = 0; i < QK_K * 4 / il; ++i) {
        std::memcpy(&out.qs[i * il], &in[i % 8].qs[(i / 8) * il], il);
    }
    uint8_t s[8], m[8];
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 8; j++) {
            s[j] = in[j].scales[i] & 63;
            m[j] = in[j].scales[i + 4] & 63;
        }
        uint8_t * o = &out.scales[i * 12];
        for (int j = 0; j < 4; j++) {
            o[j] = (s[j] & 63) + ((s[j + 4] & 48) << 2);
            o[j + 4] = (m[j] & 63) + ((m[j + 4] & 48) << 2);
            o[j + 8] = (s[j + 4] & 15) + ((m[j + 4] & 15) << 4);
        }
    }
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 8; j++) {
            s[j] = ((in[j].scales[i] & 192) >> 2) | (in[j].scales[i + 8] & 15);
            m[j] = ((in[j].scales[i + 4] & 192) >> 2) | ((in[j].scales[i + 8] & 240) >> 4);
        }
        uint8_t * o = &out.scales[i * 12 + 48];
        for (int j = 0; j < 4; j++) {
            o[j] = (s[j] & 63) + ((s[j + 4] & 48) << 2);
            o[j + 4] = (m[j] & 63) + ((m[j + 4] & 48) << 2);
            o[j + 8] = (s[j + 4] & 15) + ((m[j + 4] & 15) << 4);
        }
    }
    return out;
}

static block_q8_0x4 make_q8_0x4(const block_q8_0 * in) {
    constexpr int il = 8;  // the 4x8 kernels
    block_q8_0x4 out;
    for (int i = 0; i < 4; i++) {
        out.d[i] = in[i].d;
    }
    for (int i = 0; i < QK8_0 * 4 / il; ++i) {
        std::memcpy(&out.qs[i * il], &in[i % 4].qs[(i / 4) * il], il);
    }
    return out;
}

// The inverse of make_q4_Kx8: eight Q4_K blocks back from one interleaved block.
static void unmake_q4_Kx8(const block_q4_Kx8 & in, block_q4_K * out, int il) {
    for (int i = 0; i < 8; i++) {
        out[i].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.d = in.d[i];
        out[i].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.dmin = in.dmin[i];
    }
    for (int i = 0; i < QK_K * 4 / il; ++i) {
        std::memcpy(&out[i % 8].qs[(i / 8) * il], &in.qs[i * il], il);
    }
    // sc[j][t], mn[j][t]: row j's 6-bit scale and min of sub-block t (0..7)
    uint8_t sc[8][8], mn[8][8];
    for (int h = 0; h < 2; h++) {          // sub-blocks 0..3 (h = 0) and 4..7 (h = 1)
        for (int i = 0; i < 4; i++) {
            const uint8_t * o = &in.scales[h * 48 + i * 12];
            const int t = h * 4 + i;
            for (int j = 0; j < 4; j++) {
                sc[j][t] = o[j] & 63;
                mn[j][t] = o[j + 4] & 63;
                sc[j + 4][t] = ((o[j] >> 6) << 4) | (o[j + 8] & 15);
                mn[j + 4][t] = ((o[j + 4] >> 6) << 4) | (o[j + 8] >> 4);
            }
        }
    }
    for (int j = 0; j < 8; j++) {
        uint8_t * q = out[j].scales;
        for (int t = 0; t < 4; t++) {
            q[t] = (sc[j][t] & 63) | ((sc[j][t + 4] >> 4) << 6);
            q[t + 4] = (mn[j][t] & 63) | ((mn[j][t + 4] >> 4) << 6);
            q[t + 8] = (sc[j][t + 4] & 15) | ((mn[j][t + 4] & 15) << 4);
        }
    }
}

extern "C" {

// Rows of Q4_K (nrows a multiple of 8, k a multiple of 256) into 8-row interleaved blocks of il-byte
// runs (8 or 4). dst has the same size as src. Column block c of the result starts at c * 8 * row_bytes.
void brahma_repack_q4_K_8xN(const void * src, void * dst, int64_t nrows, int64_t k, int il) {
    const int64_t nb = k / QK_K;
    const block_q4_K * s = (const block_q4_K *) src;
    block_q4_Kx8 * d = (block_q4_Kx8 *) dst;
    block_q4_K tmp[8];
    for (int64_t r = 0; r < nrows; r += 8) {
        for (int64_t x = 0; x < nb; x++) {
            for (int i = 0; i < 8; i++) tmp[i] = s[x + i * nb];
            *d++ = make_q4_Kx8(tmp, il);
        }
        s += 8 * nb;
    }
}

// Rows of Q8_0 (nrows a multiple of 4, k a multiple of 32) into 4-row interleaved blocks.
void brahma_repack_q8_0_4x8(const void * src, void * dst, int64_t nrows, int64_t k) {
    const int64_t nb = k / QK8_0;
    const block_q8_0 * s = (const block_q8_0 *) src;
    block_q8_0x4 * d = (block_q8_0x4 *) dst;
    block_q8_0 tmp[4];
    for (int64_t r = 0; r < nrows; r += 4) {
        for (int64_t x = 0; x < nb; x++) {
            for (int i = 0; i < 4; i++) tmp[i] = s[x + i * nb];
            *d++ = make_q8_0x4(tmp);
        }
        s += 4 * nb;
    }
}

// The inverses: interleaved blocks back to plain rows (for kernel files and reference checks).
void brahma_unpack_q4_K_8xN(const void * src, void * dst, int64_t nrows, int64_t k, int il) {
    const int64_t nb = k / QK_K;
    const block_q4_Kx8 * s = (const block_q4_Kx8 *) src;
    block_q4_K * d = (block_q4_K *) dst;
    block_q4_K tmp[8];
    for (int64_t r = 0; r < nrows; r += 8) {
        for (int64_t x = 0; x < nb; x++) {
            unmake_q4_Kx8(*s++, tmp, il);
            for (int i = 0; i < 8; i++) d[x + i * nb] = tmp[i];
        }
        d += 8 * nb;
    }
}

void brahma_unpack_q8_0_4x8(const void * src, void * dst, int64_t nrows, int64_t k) {
    constexpr int il = 8;
    const int64_t nb = k / QK8_0;
    const block_q8_0x4 * s = (const block_q8_0x4 *) src;
    block_q8_0 * d = (block_q8_0 *) dst;
    for (int64_t r = 0; r < nrows; r += 4) {
        for (int64_t x = 0; x < nb; x++, s++) {
            for (int i = 0; i < 4; i++) d[x + i * nb].d = s->d[i];
            for (int i = 0; i < QK8_0 * 4 / il; ++i) {
                std::memcpy(&d[x + (i % 4) * nb].qs[(i / 4) * il], &s->qs[i * il], il);
            }
        }
        d += 4 * nb;
    }
}

// The Q4_K interleave ggml would pick on this CPU (ggml_repack_get_optimal_repack_type): 8 for the
// 8x8 kernels (AVX2, NEON i8mm), 4 for the 8x4 ones (NEON dotprod, e.g. Graviton3), 0 for none.
// On ARM a layout counts only when ggml-cpu was compiled with the feature too: without it the kernels
// are ggml's portable C, slower than the plain rows' vec_dot.
int brahma_repack_q4_K_il(void) {
    if (ggml_cpu_has_avx2()) return 8;
#if defined(__ARM_FEATURE_MATMUL_INT8) && defined(__ARM_FEATURE_DOTPROD)
    if (ggml_cpu_has_neon() && ggml_cpu_has_matmul_int8()) return 8;
#endif
#if defined(__ARM_FEATURE_DOTPROD)
    if (ggml_cpu_has_neon() && ggml_cpu_has_dotprod()) return 4;
#endif
    return 0;
}
// Whether ggml would pick the 4x8 Q8_0 kernels on this CPU.
int brahma_repack_q8_0_ok(void) {
    return ggml_cpu_has_neon() && ggml_cpu_has_matmul_int8();
}

}
