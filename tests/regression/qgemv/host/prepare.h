#ifndef _PREPARE_H_
#define _PREPARE_H_

#include <stdint.h>
#include <vector>
#include <ggml.h>

// Host-side preparation of one y = W x launch, shared by the harness (main.cpp) and the
// ggml-vortex backend so both hand the kernels identical planes.

enum class qgemv_engine { scalar, tcu, dcmp };

// The engine named by s ("scalar", "tcu", "dcmp"); false if s names none
bool qgemv_parse_engine(const char* s, qgemv_engine* out);
const char* qgemv_engine_name(qgemv_engine e);

// The kernel.vxbin entry for a weight type and engine, e.g. "q4_0_dcmp"; nullptr when kernel.cpp
// has none
const char* qgemv_kernel_name(ggml_type wtype, qgemv_engine e);

// ggml's CPU path pairs the 32-weight formats with Q8_0 activations and the K-quants with Q8_K
// (its vec_dot_type)
ggml_type qgemv_act_type(ggml_type wtype);

// Activations quantized and dequantized the way ggml's CPU reference does it
void qgemv_quantize_act(ggml_type xtype, const float* x, void* blocks, int64_t k);
void qgemv_dequantize_act(ggml_type xtype, const void* blocks, float* x, int64_t k);

// The weight planes (host/repack.h): quants, scales, and Q3_K's packed sub-block scales for the
// tcu and dcmp engines. blocks holds M rows of K weights in ggml's layout.
struct qgemv_weights {
  std::vector<uint8_t> qs, d, sc;
};
void qgemv_repack_weights(ggml_type wtype, qgemv_engine e, const void* blocks, uint32_t M,
                          uint32_t K, qgemv_weights& out);

// The activation planes for one vector of K, from its quantized blocks. x16 is filled only for
// the tcu and dcmp engines, bsums only for Q8_K.
struct qgemv_acts {
  std::vector<int8_t> qs;
  std::vector<float> d;
  std::vector<int16_t> bsums;
  std::vector<uint16_t> x16;
};
void qgemv_prepare_acts(ggml_type wtype, qgemv_engine e, const void* xblocks, uint32_t K,
                        qgemv_acts& out);

// DCMP's 16-entry LUT for a weight type, packed four entries per VX_DCR_DCMP_LUT0..3 word
void qgemv_dcmp_lut_words(ggml_type wtype, uint32_t words[4]);

#endif
