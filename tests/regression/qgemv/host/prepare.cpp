#include "prepare.h"
#include <cstring>
#include "repack.h"

// Q8_K is only a vec_dot_type, so ggml's type traits leave its from_float_ref and to_float
// null. libggml-base still exports both; they're declared in the internal ggml-quants.h.
extern "C" {
void quantize_row_q8_K_ref(const float* x, void* y, int64_t k);
void dequantize_row_q8_K(const void* x, float* y, int64_t k);
}

bool qgemv_parse_engine(const char* s, qgemv_engine* out) {
  for (qgemv_engine e : {qgemv_engine::scalar, qgemv_engine::tcu, qgemv_engine::dcmp}) {
    if (strcmp(s, qgemv_engine_name(e)) == 0) {
      *out = e;
      return true;
    }
  }
  return false;
}

const char* qgemv_engine_name(qgemv_engine e) {
  switch (e) {
  case qgemv_engine::scalar: return "scalar";
  case qgemv_engine::tcu:    return "tcu";
  case qgemv_engine::dcmp:   return "dcmp";
  }
  return "?";
}

const char* qgemv_kernel_name(ggml_type wtype, qgemv_engine e) {
  // rows: scalar, tcu, dcmp
  struct entry { ggml_type t; const char* k[3]; };
  static const entry table[] = {
    {GGML_TYPE_Q8_0,   {"q8_0_scalar",   "q8_0_tcu",   nullptr}},
    {GGML_TYPE_Q4_0,   {"q4_0_scalar",   "q4_0_tcu",   "q4_0_dcmp"}},
    {GGML_TYPE_IQ4_NL, {"iq4_nl_scalar", "iq4_nl_tcu", "iq4_nl_dcmp"}},
    {GGML_TYPE_MXFP4,  {"mxfp4_scalar",  "mxfp4_tcu",  "mxfp4_dcmp"}},
    {GGML_TYPE_Q4_K,   {"q4_k_scalar",   nullptr,      nullptr}},
    {GGML_TYPE_Q3_K,   {"q3_k_scalar",   "q3_k_tcu",   "q3_k_dcmp"}},
  };
  for (const auto& r : table) {
    if (r.t == wtype)
      return r.k[int(e)];
  }
  return nullptr;
}

ggml_type qgemv_act_type(ggml_type wtype) {
  return (wtype == GGML_TYPE_Q4_K || wtype == GGML_TYPE_Q3_K) ? GGML_TYPE_Q8_K : GGML_TYPE_Q8_0;
}

void qgemv_quantize_act(ggml_type xtype, const float* x, void* blocks, int64_t k) {
  if (xtype == GGML_TYPE_Q8_K)
    quantize_row_q8_K_ref(x, blocks, k);
  else
    ggml_get_type_traits(xtype)->from_float_ref(x, blocks, k);
}

void qgemv_dequantize_act(ggml_type xtype, const void* blocks, float* x, int64_t k) {
  if (xtype == GGML_TYPE_Q8_K)
    dequantize_row_q8_K(blocks, x, k);
  else
    ggml_get_type_traits(xtype)->to_float(blocks, x, k);
}

// The scale plane is raw bytes: fp16 bits for most formats, one E8M0 byte per block for MXFP4
void qgemv_repack_weights(ggml_type wtype, qgemv_engine e, const void* blocks, uint32_t M,
                          uint32_t K, qgemv_weights& out) {
  const size_t nblocks = size_t(M) * K / ggml_blck_size(wtype);
  auto& qs = out.qs;
  auto& d = out.d;
  auto fp16_scales = [&] {
    d.resize(nblocks * sizeof(uint16_t));
    return reinterpret_cast<uint16_t*>(d.data());
  };
  out.sc.clear();
  switch (wtype) {
  case GGML_TYPE_Q8_0: {
    const auto* src = static_cast<const Q8_Block*>(blocks);
    qs.resize(nblocks * sizeof(src->qs));
    repack_q8_0(src, nblocks, reinterpret_cast<int8_t*>(qs.data()), fp16_scales());
    break;
  }
  case GGML_TYPE_Q4_0: {
    const auto* src = static_cast<const Q4_Block*>(blocks);
    qs.resize(nblocks * sizeof(src->qs));
    repack_q4_0(src, nblocks, qs.data(), fp16_scales());
    break;
  }
  case GGML_TYPE_IQ4_NL: {
    const auto* src = static_cast<const IQ4NL_Block*>(blocks);
    qs.resize(nblocks * sizeof(src->qs));
    repack_iq4_nl(src, nblocks, qs.data(), fp16_scales());
    break;
  }
  case GGML_TYPE_MXFP4: {
    const auto* src = static_cast<const MXFP4_Block*>(blocks);
    qs.resize(nblocks * sizeof(src->qs));
    d.resize(nblocks);
    repack_mxfp4(src, nblocks, qs.data(), d.data());
    break;
  }
  case GGML_TYPE_Q4_K: {
    const auto* src = static_cast<const Q4K_Block*>(blocks);
    qs.resize(nblocks * sizeof(src->qs));
    d.resize(nblocks * sizeof(Q4K_Scales));
    repack_q4_k(src, nblocks, qs.data(), reinterpret_cast<Q4K_Scales*>(d.data()));
    break;
  }
  case GGML_TYPE_Q3_K: {
    const auto* src = static_cast<const Q3K_Block*>(blocks);
    if (e != qgemv_engine::scalar) {
      const size_t recs = size_t(M) * (K / Q3K_REC_WEIGHTS);
      qs.resize(recs * 2 * Q3K_REC_WORDS * sizeof(uint32_t));
      out.sc.resize(recs * 3);
      d.resize(nblocks * sizeof(uint16_t));
      repack_q3_k_dcmp(src, M, K, reinterpret_cast<uint32_t*>(qs.data()), out.sc.data(),
                       reinterpret_cast<uint16_t*>(d.data()));
      break;
    }
    qs.resize(nblocks * sizeof(src->qs));
    d.resize(nblocks * sizeof(Q3K_Meta));
    repack_q3_k(src, nblocks, qs.data(), reinterpret_cast<Q3K_Meta*>(d.data()));
    break;
  }
  default:
    qs.clear();
    d.clear();
    break;
  }
}

// The fp16 activations the tcu and dcmp engines multiply: ggml's dequantized activation vector.
// For the nibble formats each 32-block is interleaved as (j, j+16), the order a byte's two
// nibbles land in a fragment register, so the weights keep their ggml layout; the Q8_0 and Q3_K
// planes are in order already.
static void make_x16(ggml_type wtype, const std::vector<float>& x, std::vector<uint16_t>& x16) {
  const bool nibbles = (wtype != GGML_TYPE_Q8_0) && (wtype != GGML_TYPE_Q3_K);
  x16.resize(x.size());
  for (size_t i = 0; i < x.size(); ++i) {
    size_t b = i / 32, j = i % 32;
    size_t dst = nibbles ? (b * 32 + (j < 16 ? 2 * j : 2 * (j - 16) + 1)) : i;
    x16[dst] = ggml_fp32_to_fp16(x[i]);
  }
}

void qgemv_prepare_acts(ggml_type wtype, qgemv_engine e, const void* xblocks, uint32_t K,
                        qgemv_acts& out) {
  const ggml_type xtype = qgemv_act_type(wtype);
  out.qs.resize(K);
  out.d.resize(K / ggml_blck_size(xtype));
  if (xtype == GGML_TYPE_Q8_K) {
    out.bsums.resize(K / 16);
    repack_q8_k_act(static_cast<const Q8K_Block*>(xblocks), out.d.size(), out.qs.data(),
                    out.d.data(), out.bsums.data());
  } else {
    out.bsums.clear();
    repack_q8_0_act(static_cast<const Q8_Block*>(xblocks), out.d.size(), out.qs.data(),
                    out.d.data());
  }
  if (e == qgemv_engine::scalar) {
    out.x16.clear();
    return;
  }
  std::vector<float> x(K);
  qgemv_dequantize_act(xtype, xblocks, x.data(), K);
  make_x16(wtype, x, out.x16);
}

// The same int8 tables the kernels decode with
void qgemv_dcmp_lut_words(ggml_type wtype, uint32_t words[4]) {
  static const int8_t q4_0[16] = {-8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7};
  static const int8_t iq4_nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
  static const int8_t mxfp4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
  // a 3-bit code is q + 4; entries 8..15 are not used
  static const int8_t q3_k[16] = {-4, -3, -2, -1, 0, 1, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0};
  const int8_t* lut = (wtype == GGML_TYPE_Q4_0)   ? q4_0
                    : (wtype == GGML_TYPE_IQ4_NL) ? iq4_nl
                    : (wtype == GGML_TYPE_Q3_K)   ? q3_k
                                                  : mxfp4;
  for (uint32_t w = 0; w < 4; ++w) {
    words[w] = 0;
    for (uint32_t j = 0; j < 4; ++j)
      words[w] |= uint32_t(uint8_t(lut[4 * w + j])) << (8 * j);
  }
}
