// The tcu and dcmp engines' y = W x, bit for bit, in host code. It reproduces the weight
// decode (fp16(LUT[q] * scale), one fp16 rounding), the fp16 activations (ggml's Q8_0
// activations dequantized) and the TCU's fused accumulation, with the simulator's own TfrFedp.
// It lets a host program see what the engines would compute for real weights, without a
// device: emul_check.cpp proves it against the simulators' yhash.
#ifndef _TCU_EMUL_H_
#define _TCU_EMUL_H_

#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>
#include <fedp.h>
#include <ggml.h>
#include "../blocks.h"

namespace tcu_emul {

inline float fp16_bits(uint16_t h) { return ggml_fp16_to_fp32(h); }
inline uint16_t fp16_of(float f) { return ggml_fp32_to_fp16(f); }

// Where position p of a row's K weights sits in ggml's block order: the 4-bit formats pack
// element j (low nibble) and j+16 (high nibble) into one byte, so a fragment register holds
// the pair; Q8_0 and Q3_K are in order.
inline bool nibble_format(ggml_type t) {
  return t == GGML_TYPE_Q4_0 || t == GGML_TYPE_IQ4_NL || t == GGML_TYPE_MXFP4;
}
inline size_t position_index(ggml_type t, size_t p) {
  if (!nibble_format(t))
    return p;
  const size_t b = p / 32, q = p % 32;
  return b * 32 + ((q % 2 == 0) ? q / 2 : 16 + q / 2);
}

// Row m of W in fragment position order: K fp16 values, as the engines decode them.
inline void decode_row(ggml_type t, const void* w, size_t m, size_t K, uint16_t* out) {
  const uint8_t* base = static_cast<const uint8_t*>(w) + m * ggml_row_size(t, K);
  switch (t) {
  case GGML_TYPE_Q8_0: {
    auto blk = reinterpret_cast<const Q8_Block*>(base);
    for (size_t k = 0; k < K; ++k)
      out[k] = fp16_of(float(blk[k / 32].qs[k % 32]) * fp16_bits(blk[k / 32].d));
    break;
  }
  case GGML_TYPE_Q4_0: {
    auto blk = reinterpret_cast<const Q4_Block*>(base);
    for (size_t p = 0; p < K; ++p) {
      const size_t i = position_index(t, p), b = p / 32, j = i % 32;
      const uint8_t byte = blk[b].qs[j % 16];
      const int q = (j < 16) ? (byte & 15) : (byte >> 4);
      out[p] = fp16_of(float(q - 8) * fp16_bits(blk[b].d));
    }
    break;
  }
  case GGML_TYPE_IQ4_NL: {
    auto blk = reinterpret_cast<const IQ4NL_Block*>(base);
    for (size_t p = 0; p < K; ++p) {
      const size_t i = position_index(t, p), b = p / 32, j = i % 32;
      const uint8_t byte = blk[b].qs[j % 16];
      const int q = (j < 16) ? (byte & 15) : (byte >> 4);
      out[p] = fp16_of(float(kvalues_iq4nl[q]) * fp16_bits(blk[b].d));
    }
    break;
  }
  case GGML_TYPE_MXFP4: {
    auto blk = reinterpret_cast<const MXFP4_Block*>(base);
    for (size_t p = 0; p < K; ++p) {
      const size_t i = position_index(t, p), b = p / 32, j = i % 32;
      const uint8_t byte = blk[b].qs[j % 16];
      const int q = (j < 16) ? (byte & 15) : (byte >> 4);
      out[p] = fp16_of(float(kvalues_mxfp4[q]) * e8m0_to_fp32_half(blk[b].e));
    }
    break;
  }
  case GGML_TYPE_Q3_K: {
    auto blk = reinterpret_cast<const Q3K_Block*>(base);
    for (size_t k = 0; k < K; ++k) {
      const Q3K_Block& b = blk[k / 256];
      const size_t i = k % 256, half = i / 128, j = i % 128, shift = 2 * (j / 32), l = j % 32;
      const int q2 = (b.qs[32 * half + l] >> shift) & 3;
      const int hi = (b.hmask[l] >> (4 * half + j / 32)) & 1;
      const float s = fp16_bits(b.d) * float(get_scale_k3(int(i / 16), b.scales));
      out[k] = fp16_of(float((q2 | (hi << 2)) - 4) * s);
    }
    break;
  }
  default:
    ggml_abort(__FILE__, __LINE__, "tcu_emul: unsupported weight type");
  }
}

// y[m] for one row, K fp16 weights in position order and the fp16 activations in the same
// order: a tile step is one FEDP over four weights (two registers), and the accumulator runs
// through every step of the row.
inline float dot_row(const uint16_t* w16, const uint16_t* x16, size_t K) {
  TfrFedp fedp(5, 10); // fp16
  float acc = 0.0f;
  for (size_t k = 0; k < K; k += 4) {
    uint32_t a[2] = {uint32_t(w16[k]) | (uint32_t(w16[k + 1]) << 16),
                     uint32_t(w16[k + 2]) | (uint32_t(w16[k + 3]) << 16)};
    uint32_t b[2] = {uint32_t(x16[k]) | (uint32_t(x16[k + 1]) << 16),
                     uint32_t(x16[k + 2]) | (uint32_t(x16[k + 3]) << 16)};
    acc = fedp(a, b, acc, 2);
  }
  return acc;
}

// The activations the engines multiply, in position order: fp16 of the dequantized vector.
inline void make_x16(ggml_type t, const std::vector<float>& x_deq, std::vector<uint16_t>& x16) {
  x16.resize(x_deq.size());
  for (size_t p = 0; p < x_deq.size(); ++p)
    x16[p] = fp16_of(x_deq[position_index(t, p)]);
}

// y = W x for M rows; x16 is in position order (make_x16)
inline void gemv(ggml_type t, const void* w, size_t M, size_t K, const std::vector<uint16_t>& x16,
                 float* y, unsigned threads = 0) {
  if (threads == 0)
    threads = std::max(1u, std::thread::hardware_concurrency());
  std::vector<std::thread> pool;
  auto work = [&](size_t lo, size_t hi) {
    std::vector<uint16_t> row(K);
    for (size_t m = lo; m < hi; ++m) {
      decode_row(t, w, m, K, row.data());
      y[m] = dot_row(row.data(), x16.data(), K);
    }
  };
  for (unsigned i = 0; i < threads; ++i) {
    size_t lo = M * i / threads, hi = M * (i + 1) / threads;
    if (lo < hi)
      pool.emplace_back(work, lo, hi);
  }
  for (auto& th : pool)
    th.join();
}

} // namespace tcu_emul

#endif
