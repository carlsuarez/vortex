#include "blocks.h"
#include "common.h"
#include <vx_spawn2.h>

// Entry points are named <type>_<engine>; main.cpp resolves them from --type and --engine.
__kernel void q8_0_scalar(kernel_arg_t *__UNIFORM__ arg) {
  auto w_qs = reinterpret_cast<const int8_t *>(arg->w_qs_addr); // [M][K]
  auto w_d = reinterpret_cast<const uint16_t *>(arg->w_d_addr); // [M][K/32], fp16 bits
  auto x_qs = reinterpret_cast<const int8_t *>(arg->x_qs_addr); // [K]
  auto x_d = reinterpret_cast<const float *>(arg->x_d_addr);    // [K/32], fp32
  auto y = reinterpret_cast<float *>(arg->y_addr);
  uint32_t M = arg->M, K = arg->K, nb = K / 32;

  uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= M)
    return;

  const int8_t *wq = w_qs + row * K;
  const uint16_t *wd = w_d + row * nb;
  float sum = 0.0f;
  for (uint32_t b = 0; b < nb; ++b) {
    int32_t sumi = 0;
#pragma unroll 8
    for (int j = 0; j < 32; ++j)
      sumi += wq[b * 32 + j] * x_qs[b * 32 + j];
    sum += sumi * (fp16_to_fp32(wd[b]) * x_d[b]);
  }
  y[row] = sum;
}

__kernel void q4_0_scalar(kernel_arg_t *__UNIFORM__ arg) {
  auto w_qs = reinterpret_cast<const uint8_t *>(arg->w_qs_addr); // [M][K/2]
  auto w_d = reinterpret_cast<const uint16_t *>(arg->w_d_addr);  // [M][K/32], fp16 bits
  auto x_qs = reinterpret_cast<const int8_t *>(arg->x_qs_addr);  // [K]
  auto x_d = reinterpret_cast<const float *>(arg->x_d_addr);     // [K/32], fp32
  auto y = reinterpret_cast<float *>(arg->y_addr);
  uint32_t M = arg->M, K = arg->K, nb = K / 32;

  uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= M)
    return;

  const uint8_t *wq = w_qs + row * (K / 2);
  const uint16_t *wd = w_d + row * nb;
  float sum = 0.0f;
  for (uint32_t b = 0; b < nb; ++b) {
    int32_t sumi0 = 0;
    int32_t sumi1 = 0;
#pragma unroll 4
    for (int j = 0; j < 16; ++j) {
      const int byte = wq[b * 16 + j];
      sumi0 += ((byte & 0x0F) - 8) * x_qs[b * 32 + j];
      sumi1 += ((byte >> 4) - 8) * x_qs[b * 32 + j + 16];
    }

    int sumi = sumi0 + sumi1;
    sum += sumi * (fp16_to_fp32(wd[b]) * x_d[b]);
  }
  y[row] = sum;
}

__kernel void iq4_nl_scalar(kernel_arg_t *__UNIFORM__ arg) {
  auto w_qs = reinterpret_cast<const uint8_t *>(arg->w_qs_addr); // [M][K/2]
  auto w_d = reinterpret_cast<const uint16_t *>(arg->w_d_addr);  // [M][K/32], fp16 bits
  auto x_qs = reinterpret_cast<const int8_t *>(arg->x_qs_addr);  // [K]
  auto x_d = reinterpret_cast<const float *>(arg->x_d_addr);     // [K/32], fp32
  auto y = reinterpret_cast<float *>(arg->y_addr);
  uint32_t M = arg->M, K = arg->K, nb = K / 32;

  uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= M)
    return;

  const uint8_t *wq = w_qs + row * (K / 2);
  const uint16_t *wd = w_d + row * nb;
  float sum = 0.0f;
  for (uint32_t b = 0; b < nb; ++b) {
    int32_t sumi0 = 0;
    int32_t sumi1 = 0;
#pragma unroll 4
    for (int j = 0; j < 16; ++j) {
      const int byte = wq[b * 16 + j];
      sumi0 += kvalues_iq4nl[byte & 0x0F] * x_qs[b * 32 + j];
      sumi1 += kvalues_iq4nl[byte >> 4] * x_qs[b * 32 + j + 16];
    }

    int sumi = sumi0 + sumi1;
    sum += sumi * (fp16_to_fp32(wd[b]) * x_d[b]);
  }
  y[row] = sum;
}

__kernel void mxfp4_scalar(kernel_arg_t *__UNIFORM__ arg) {
  auto w_qs = reinterpret_cast<const uint8_t *>(arg->w_qs_addr); // [M][K/2]
  auto w_e = reinterpret_cast<const uint8_t *>(arg->w_d_addr);   // [M][K/32], E8M0
  auto x_qs = reinterpret_cast<const int8_t *>(arg->x_qs_addr);  // [K]
  auto x_d = reinterpret_cast<const float *>(arg->x_d_addr);     // [K/32], fp32
  auto y = reinterpret_cast<float *>(arg->y_addr);
  uint32_t M = arg->M, K = arg->K, nb = K / 32;

  uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= M)
    return;

  const uint8_t *wq = w_qs + row * (K / 2);
  const uint8_t *we = w_e + row * nb;
  float sum = 0.0f;
  for (uint32_t b = 0; b < nb; ++b) {
    int32_t sumi0 = 0;
    int32_t sumi1 = 0;
#pragma unroll 4
    for (int j = 0; j < 16; ++j) {
      const int byte = wq[b * 16 + j];
      sumi0 += kvalues_mxfp4[byte & 0x0F] * x_qs[b * 32 + j];
      sumi1 += kvalues_mxfp4[byte >> 4] * x_qs[b * 32 + j + 16];
    }

    int sumi = sumi0 + sumi1;
    sum += sumi * (e8m0_to_fp32_half(we[b]) * x_d[b]);
  }
  y[row] = sum;
}

// Q4_K weights with Q8_K activations, ported from ggml's vec_dot_q4_K_q8_K. Per 256-weight
// block, sum_k w*x = xd * (d * sum_j sc_j * sum(q*xq) - dmin * sum_j m_j * sum(xq)), where
// j runs over the 8 sub-blocks of 32. The integer sums are exact; bsums supplies sum(xq)
// per 16 quants, so the min term costs 16 multiply-adds instead of 256.
__kernel void q4_k_scalar(kernel_arg_t *__UNIFORM__ arg) {
  auto w_qs = reinterpret_cast<const uint8_t *>(arg->w_qs_addr);     // [M][K/2]
  auto w_s = reinterpret_cast<const Q4K_Scales *>(arg->w_d_addr);    // [M][K/256]
  auto x_qs = reinterpret_cast<const int8_t *>(arg->x_qs_addr);      // [K]
  auto x_d = reinterpret_cast<const float *>(arg->x_d_addr);         // [K/256], fp32
  auto x_bsums = reinterpret_cast<const int16_t *>(arg->x_bsums_addr); // [K/16]
  auto y = reinterpret_cast<float *>(arg->y_addr);
  uint32_t M = arg->M, K = arg->K, nb = K / 256;

  uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= M)
    return;

  const uint8_t *wq = w_qs + row * (K / 2);
  const Q4K_Scales *ws = w_s + row * nb;
  float sum = 0.0f;
  for (uint32_t b = 0; b < nb; ++b) {
    const uint8_t *q4 = wq + b * 128;
    const int8_t *q8 = x_qs + b * 256;
    const int16_t *bs = x_bsums + b * 16;

    uint8_t sc[8], mn[8];
    for (int j = 0; j < 8; ++j)
      get_scale_min_k4(j, ws[b].scales, &sc[j], &mn[j]);

    // Sub-blocks 2g and 2g+1 share 32 bytes: the low nibbles, then the high nibbles
    int32_t sumi = 0;
    for (int g = 0; g < 4; ++g) {
      int32_t lo = 0, hi = 0;
#pragma unroll 4
      for (int l = 0; l < 32; ++l) {
        const int byte = q4[g * 32 + l];
        lo += (byte & 0x0F) * q8[g * 64 + l];
        hi += (byte >> 4) * q8[g * 64 + 32 + l];
      }
      sumi += sc[2 * g] * lo + sc[2 * g + 1] * hi;
    }

    // Sub-block j covers bsums 2j and 2j+1
    int32_t summ = 0;
    for (int j = 0; j < 16; ++j)
      summ += bs[j] * mn[j / 2];

    const float xd = x_d[b];
    sum += (fp16_to_fp32(ws[b].d) * xd) * sumi - (fp16_to_fp32(ws[b].dmin) * xd) * summ;
  }
  y[row] = sum;
}

// Q3_K weights with Q8_K activations, ported from ggml's vec_dot_q3_K_q8_K. Per block,
// sum_k w*x = xd * d * sum_j (sc_j - 32) * sum(q3 * xq), with j over the 16 sub-blocks of
// 16 and q3 = q2 - (hbit ? 0 : 4) in -4..3. There is no min term, so bsums go unused.
__kernel void q3_k_scalar(kernel_arg_t *__UNIFORM__ arg) {
  auto w_qs = reinterpret_cast<const uint8_t *>(arg->w_qs_addr);   // [M][K/4]
  auto w_m = reinterpret_cast<const Q3K_Meta *>(arg->w_d_addr);    // [M][K/256]
  auto x_qs = reinterpret_cast<const int8_t *>(arg->x_qs_addr);    // [K]
  auto x_d = reinterpret_cast<const float *>(arg->x_d_addr);       // [K/256], fp32
  auto y = reinterpret_cast<float *>(arg->y_addr);
  uint32_t M = arg->M, K = arg->K, nb = K / 256;

  uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= M)
    return;

  const uint8_t *wq = w_qs + row * (K / 4);
  const Q3K_Meta *wm = w_m + row * nb;
  float sum = 0.0f;
  for (uint32_t b = 0; b < nb; ++b) {
    const uint8_t *hm = wm[b].hmask;
    const uint8_t *sc = wm[b].scales;
    const int8_t *q8 = x_qs + b * 256;

    int32_t sumi = 0;
    for (int h = 0; h < 2; ++h) {        // 128-weight halves
      const uint8_t *q3 = wq + b * 64 + h * 32;
      for (int s = 0; s < 4; ++s) {      // 2-bit field, weights 32s..32s+31 of the half
        const int shift = 2 * s;
        const uint8_t m = 1u << (4 * h + s);
        for (int t = 0; t < 2; ++t) {    // two 16-weight sub-blocks
          const int base = t * 16;
          const int8_t *x = q8 + h * 128 + s * 32 + base;
          int32_t sub = 0;
#pragma unroll 4
          for (int l = 0; l < 16; ++l) {
            const int q = ((q3[base + l] >> shift) & 3) - ((hm[base + l] & m) ? 0 : 4);
            sub += q * x[l];
          }
          sumi += get_scale_k3(h * 8 + s * 2 + t, sc) * sub;
        }
      }
    }
    sum += (fp16_to_fp32(wm[b].d) * x_d[b]) * sumi;
  }
  y[row] = sum;
}

#ifdef VX_CFG_EXT_TCU_ENABLE
#include <vx_intrinsics.h>
#include <vx_tensor.h>

// tcu and dcmp engines: one warp per tileM rows. Each K tile of weights is decoded to fp16
// straight into fragment A, already scaled, and multiplied on the TCU against the fp16
// activations in fragment B; the accumulator stays fp32 across the whole row. The tcu engine
// decodes in software, the dcmp engine with DCMP.LD; both compute fp16(LUT[q] * scale) with
// the same fp32 product and RNE rounding, so their outputs are bit-identical.
namespace vt = vortex::tensor;
using tcu_ctx = vt::wmma_context<VX_CFG_NUM_THREADS, vt::fp16, vt::fp32, false, 8, 0, false>;
static_assert(32 % tcu_ctx::tileK == 0, "a K tile must not straddle a 32-weight block");

enum class wfmt_t { q8_0, q4_0, iq4_nl, mxfp4 };

// Logical index of every element, which load_matrix_sync scatters exactly as it would the
// data: the lane learns which (row, k) each of its fragment registers holds.
template <typename T, uint32_t N>
struct coord_table_t {
  T v[N];
  constexpr coord_table_t() : v() {
    for (uint32_t i = 0; i < N; ++i)
      v[i] = T(i);
  }
};
static constexpr coord_table_t<uint16_t, tcu_ctx::tileM * tcu_ctx::tileK> a_coords{};
static constexpr coord_table_t<float, tcu_ctx::tileM * tcu_ctx::tileN> c_coords{};

// bit casts: a memcpy through an array would round-trip the stack
static inline float pack_fp16x2(float lo, float hi) {
  uint32_t l = __builtin_bit_cast(uint16_t, (_Float16)lo);
  uint32_t h = __builtin_bit_cast(uint16_t, (_Float16)hi);
  return bits_to_fp32(l | (h << 16));
}

static inline float fp16_bits_to_fp32(uint16_t h) {
#ifdef VX_CFG_EXT_ZFHMIN_ENABLE
  // one fcvt.s.h, exact like the bit-twiddling fallback
  return float(__builtin_bit_cast(_Float16, h));
#else
  return fp16_to_fp32(h);
#endif
}

template <wfmt_t F>
static inline float weight_scale(const uint8_t *w_d, uint32_t i) {
  if constexpr (F == wfmt_t::mxfp4) {
    return e8m0_to_fp32_half(w_d[i]);
  } else {
#ifdef VX_CFG_EXT_ZFHMIN_ENABLE
    // one fcvt.s.h, exact like the bit-twiddling fallback
    return float(reinterpret_cast<const _Float16 *>(w_d)[i]);
#else
    return fp16_to_fp32(reinterpret_cast<const uint16_t *>(w_d)[i]);
#endif
  }
}

template <wfmt_t F>
static inline int32_t lut(uint32_t q) {
  if constexpr (F == wfmt_t::q4_0)
    return int32_t(q) - 8;
  else if constexpr (F == wfmt_t::iq4_nl)
    return kvalues_iq4nl[q];
  else
    return kvalues_mxfp4[q];
}

// p points at the register's two weights: two int8 for Q8_0, else one byte of nibbles
template <wfmt_t F, bool dcmp>
static inline float decode_pair(const uint8_t *p, float s) {
  if constexpr (F == wfmt_t::q8_0) {
    return pack_fp16x2(float(int8_t(p[0])) * s, float(int8_t(p[1])) * s);
  } else if constexpr (dcmp) {
#ifdef VX_CFG_EXT_DCMP_ENABLE
    return vx_dcmp_ld(p, s);
#endif
  } else {
    uint32_t byte = *p;
    return pack_fp16x2(float(lut<F>(byte & 0xf)) * s, float(lut<F>(byte >> 4)) * s);
  }
}

template <wfmt_t F, bool dcmp>
static inline void qgemv_tcu(kernel_arg_t *arg) {
  constexpr uint32_t TM = tcu_ctx::tileM, TN = tcu_ctx::tileN, TK = tcu_ctx::tileK;
  constexpr uint32_t NRA = tcu_ctx::fragment_a::NR, NRC = tcu_ctx::fragment_acc::NR;
  constexpr bool nibbles = (F != wfmt_t::q8_0);
  auto w_qs = reinterpret_cast<const uint8_t *>(arg->w_qs_addr);
  auto w_d = reinterpret_cast<const uint8_t *>(arg->w_d_addr);
  auto x16 = reinterpret_cast<const uint16_t *>(arg->x16_addr);
  auto y = reinterpret_cast<float *>(arg->y_addr);
  uint32_t M = arg->M, K = arg->K, nb = K / 32;
  uint32_t tile_row = blockIdx.x * TM;

  tcu_ctx::fragment_a fa;
  tcu_ctx::fragment_b fb;
  tcu_ctx::fragment_acc fc;

  // A lane's A registers come in pairs (2j, 2j+1) on one weight row, K-adjacent, with the row
  // stepping between pairs, so the lane needs one scale and one row pointer per pair. Per-
  // register state would not fit in registers, and spill stores reach DRAM through the
  // write-through L1. The probe checks the layout, and a lane that sees another one poisons
  // its output so the test fails.
  constexpr uint32_t NP = NRA / 2;
  tcu_ctx::load_matrix_sync(fa, a_coords.v, TK);
  uint32_t idx0 = fp32_to_bits(fa.data[0]) & 0xffff;
  uint32_t row0 = idx0 / TK, col0 = idx0 % TK;
  uint32_t row_step = (fp32_to_bits(fa.data[2]) & 0xffff) / TK - row0;
  uint32_t col_step = (fp32_to_bits(fa.data[1]) & 0xffff) % TK - col0;
  bool layout_ok = true;
  for (uint32_t i = 0; i < NRA; ++i) {
    uint32_t idx = fp32_to_bits(fa.data[i]) & 0xffff;
    layout_ok &= (idx == (row0 + (i / 2) * row_step) * TK + col0 + (i % 2) * col_step);
  }
  // byte distance between a pair's two registers
  uint32_t q_pair = nibbles ? col_step / 2 : col_step;

  // Rows past M read row M-1 with a zero scale.
  const uint8_t *q_row[NP];
  uint32_t d_row[NP];
  uint32_t valid = 0;
  for (uint32_t j = 0; j < NP; ++j) {
    uint32_t row = tile_row + row0 + j * row_step;
    valid |= uint32_t(row < M) << j;
    row = (row < M) ? row : M - 1;
    d_row[j] = row * nb;
    q_row[j] = w_qs + (nibbles ? (row * (K / 2) + col0 / 2) : (row * K + col0));
  }

  tcu_ctx::fill_fragment(fc, 0);
  for (uint32_t b = 0; b < nb; ++b) {
    float s[NP];
    for (uint32_t j = 0; j < NP; ++j)
      s[j] = ((valid >> j) & 1) ? weight_scale<F>(w_d, d_row[j] + b) : 0.0f;
    // unrolling this loop runs out of integer registers (DCMP.LD has no address immediate,
    // so each load holds its own address) and spills the scales
#pragma clang loop unroll(disable)
    for (uint32_t t = 0; t < 32 / TK; ++t) {
      uint32_t k0 = b * 32 + t * TK;
      uint32_t q0 = nibbles ? (k0 / 2) : k0;
      for (uint32_t j = 0; j < NP; ++j) {
        fa.data[2 * j] = decode_pair<F, dcmp>(q_row[j] + q0, s[j]);
        fa.data[2 * j + 1] = decode_pair<F, dcmp>(q_row[j] + q0 + q_pair, s[j]);
      }
      // ldm 0 repeats x in every column of B; column 0 of the result is y
      tcu_ctx::load_matrix_sync<vt::col_major>(fb, x16 + k0, 0);
      tcu_ctx::mma_sync(fc, fa, fb, fc);
    }
  }

  tcu_ctx::fragment_acc pc;
  tcu_ctx::load_matrix_sync(pc, c_coords.v, TN);
  for (uint32_t i = 0; i < NRC; ++i) {
    uint32_t idx = uint32_t(pc.data[i]);
    uint32_t row = tile_row + idx / TN;
    if (idx % TN == 0 && row < M)
      y[row] = layout_ok ? fc.data[i] : __builtin_nanf("");
  }
}

__kernel void q8_0_tcu(kernel_arg_t *__UNIFORM__ arg) { qgemv_tcu<wfmt_t::q8_0, false>(arg); }
__kernel void q4_0_tcu(kernel_arg_t *__UNIFORM__ arg) { qgemv_tcu<wfmt_t::q4_0, false>(arg); }
__kernel void iq4_nl_tcu(kernel_arg_t *__UNIFORM__ arg) { qgemv_tcu<wfmt_t::iq4_nl, false>(arg); }
__kernel void mxfp4_tcu(kernel_arg_t *__UNIFORM__ arg) { qgemv_tcu<wfmt_t::mxfp4, false>(arg); }

#ifdef VX_CFG_EXT_DCMP_ENABLE
__kernel void q4_0_dcmp(kernel_arg_t *__UNIFORM__ arg) { qgemv_tcu<wfmt_t::q4_0, true>(arg); }
__kernel void iq4_nl_dcmp(kernel_arg_t *__UNIFORM__ arg) { qgemv_tcu<wfmt_t::iq4_nl, true>(arg); }
__kernel void mxfp4_dcmp(kernel_arg_t *__UNIFORM__ arg) { qgemv_tcu<wfmt_t::mxfp4, true>(arg); }
#endif

// Q3_K tcu and dcmp engines: the same tile loop on blocks.h's 3-bit layout. A record is 64
// weights of K, so it takes 8 tiles and its three words are read once per row. Units 0..14 are
// fields of those words; unit 15 is gathered from the words' top bits. The scales are two-level,
// d * (sc - 32), and a lane needs one per row every two tiles.
template <bool dcmp>
static inline float q3k_codes(uint32_t field, float s) {
  if constexpr (dcmp) {
#ifdef VX_CFG_EXT_DCMP_ENABLE
    return vx_dcmp_r3<0>(field, s);
#endif
  } else {
    return pack_fp16x2(float(int32_t(field & 7) - 4) * s, float(int32_t((field >> 3) & 7) - 4) * s);
  }
}

// Unit U (0..15) of a row's record, from its three words
template <bool dcmp, uint32_t U>
static inline float q3k_unit(const uint32_t (&w)[Q3K_REC_WORDS], float s) {
  if constexpr (U < 15) {
    const uint32_t word = w[U / 5];
    if constexpr (dcmp) {
#ifdef VX_CFG_EXT_DCMP_ENABLE
      return vx_dcmp_r3<U % 5>(word, s);
#endif
    } else {
      return q3k_codes<false>((word >> (6 * (U % 5))) & 63, s);
    }
  } else {
    return q3k_codes<dcmp>((w[0] >> 30) | ((w[1] >> 30) << 2) | ((w[2] >> 30) << 4), s);
  }
}

template <bool dcmp>
struct q3k_record {
  static constexpr uint32_t NP = tcu_ctx::fragment_a::NR / 2;

  uint32_t w[NP][Q3K_REC_WORDS]; // the rows' code words
  uint32_t v[NP];                // the rows' four scales, 6 raw bits each
  float s[NP];                   // the current sub-block's scales

  // Tile T of the record: the sub-block's scales, every second tile, then units 2T and 2T + 1.
  template <uint32_t T>
  inline void tile(tcu_ctx::fragment_a &fa, tcu_ctx::fragment_b &fb, tcu_ctx::fragment_acc &fc,
                   const float (&d)[NP], const uint16_t *x) {
    if constexpr (T % 2 == 0) {
      for (uint32_t j = 0; j < NP; ++j)
        s[j] = d[j] * float(int32_t((v[j] >> (6 * (T / 2))) & 63) - 32);
    }
    for (uint32_t j = 0; j < NP; ++j) {
      fa.data[2 * j] = q3k_unit<dcmp, 2 * T>(w[j], s[j]);
      fa.data[2 * j + 1] = q3k_unit<dcmp, 2 * T + 1>(w[j], s[j]);
    }
    // ldm 0 repeats x in every column of B; column 0 of the result is y
    tcu_ctx::load_matrix_sync<vt::col_major>(fb, x + T * tcu_ctx::tileK, 0);
    tcu_ctx::mma_sync(fc, fa, fb, fc);
  }
};

template <bool dcmp>
static inline void qgemv_q3k(kernel_arg_t *arg) {
  constexpr uint32_t TM = tcu_ctx::tileM, TN = tcu_ctx::tileN, TK = tcu_ctx::tileK;
  constexpr uint32_t NRA = tcu_ctx::fragment_a::NR, NRC = tcu_ctx::fragment_acc::NR;
  constexpr uint32_t NP = NRA / 2;
  static_assert(TK == 8 && Q3K_REC_WEIGHTS == 8 * TK, "a record is 8 tiles of 8 weights");
  auto w_qs = reinterpret_cast<const uint32_t *>(arg->w_qs_addr);
  auto w_sc = reinterpret_cast<const uint8_t *>(arg->w_sc_addr);
  auto w_d = reinterpret_cast<const uint16_t *>(arg->w_d_addr);
  auto x16 = reinterpret_cast<const uint16_t *>(arg->x16_addr);
  auto y = reinterpret_cast<float *>(arg->y_addr);
  uint32_t M = arg->M, K = arg->K, recs = K / Q3K_REC_WEIGHTS, nb = K / 256;
  uint32_t tile_row = blockIdx.x * TM;

  tcu_ctx::fragment_a fa;
  tcu_ctx::fragment_b fb;
  tcu_ctx::fragment_acc fc;

  // The lane's rows and tile columns, probed and checked as in qgemv_tcu. Its four columns are
  // pairs h and h + 2 of the tile's 8 weights (blocks.h), so its code stream is that half's.
  tcu_ctx::load_matrix_sync(fa, a_coords.v, TK);
  uint32_t idx0 = fp32_to_bits(fa.data[0]) & 0xffff;
  uint32_t row0 = idx0 / TK, col0 = idx0 % TK;
  uint32_t row_step = (fp32_to_bits(fa.data[2]) & 0xffff) / TK - row0;
  uint32_t col_step = (fp32_to_bits(fa.data[1]) & 0xffff) % TK - col0;
  uint32_t half = col0 / 2;
  bool layout_ok = (col_step == 4) && (col0 == 0 || col0 == 2);
  for (uint32_t i = 0; i < NRA; ++i) {
    uint32_t idx = fp32_to_bits(fa.data[i]) & 0xffff;
    layout_ok &= (idx == (row0 + (i / 2) * row_step) * TK + col0 + (i % 2) * col_step);
  }

  // Rows past M read row M-1 with a zero scale.
  const uint32_t *cp[NP];
  const uint8_t *sp[NP];
  const uint16_t *dp[NP];
  uint32_t valid = 0;
  for (uint32_t j = 0; j < NP; ++j) {
    uint32_t row = tile_row + row0 + j * row_step;
    valid |= uint32_t(row < M) << j;
    row = (row < M) ? row : M - 1;
    cp[j] = w_qs + (row * 2 + half) * recs * Q3K_REC_WORDS;
    sp[j] = w_sc + row * recs * 3;
    dp[j] = w_d + row * nb;
  }

  tcu_ctx::fill_fragment(fc, 0);
  for (uint32_t b = 0; b < nb; ++b) {
    float d[NP];
    for (uint32_t j = 0; j < NP; ++j)
      d[j] = ((valid >> j) & 1) ? fp16_bits_to_fp32(dp[j][b]) : 0.0f;
    for (uint32_t r = 0; r < 4; ++r) {
      q3k_record<dcmp> rec;
      for (uint32_t j = 0; j < NP; ++j) {
        for (uint32_t i = 0; i < Q3K_REC_WORDS; ++i)
          rec.w[j][i] = cp[j][i];
        rec.v[j] = uint32_t(sp[j][0]) | (uint32_t(sp[j][1]) << 8) | (uint32_t(sp[j][2]) << 16);
        cp[j] += Q3K_REC_WORDS;
        sp[j] += 3;
      }
      const uint16_t *x = x16 + (b * 4 + r) * Q3K_REC_WEIGHTS;
      rec.template tile<0>(fa, fb, fc, d, x);
      rec.template tile<1>(fa, fb, fc, d, x);
      rec.template tile<2>(fa, fb, fc, d, x);
      rec.template tile<3>(fa, fb, fc, d, x);
      rec.template tile<4>(fa, fb, fc, d, x);
      rec.template tile<5>(fa, fb, fc, d, x);
      rec.template tile<6>(fa, fb, fc, d, x);
      rec.template tile<7>(fa, fb, fc, d, x);
    }
  }

  tcu_ctx::fragment_acc pc;
  tcu_ctx::load_matrix_sync(pc, c_coords.v, TN);
  for (uint32_t i = 0; i < NRC; ++i) {
    uint32_t idx = uint32_t(pc.data[i]);
    uint32_t row = tile_row + idx / TN;
    if (idx % TN == 0 && row < M)
      y[row] = layout_ok ? fc.data[i] : __builtin_nanf("");
  }
}

__kernel void q3_k_tcu(kernel_arg_t *__UNIFORM__ arg) { qgemv_q3k<false>(arg); }

#ifdef VX_CFG_EXT_DCMP_ENABLE
__kernel void q3_k_dcmp(kernel_arg_t *__UNIFORM__ arg) { qgemv_q3k<true>(arg); }
#endif
#endif // VX_CFG_EXT_TCU_ENABLE
