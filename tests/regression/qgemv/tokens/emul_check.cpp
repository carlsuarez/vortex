// Checks tcu_emul.h against the harness: it generates the same data (--type, -m, -k, --seed)
// and prints the fp32 outputs' FNV hash, which must equal QGEMV_RESULT's yhash of the tcu and
// dcmp engines. Build and run it in the container; see the Makefile.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include "tcu_emul.h"

extern "C" {
void quantize_row_q8_K_ref(const float* x, void* y, int64_t k);
void dequantize_row_q8_K(const void* x, float* y, int64_t k);
}

static uint32_t fnv1a(const std::vector<float>& y) {
  uint32_t h = 2166136261u;
  for (float v : y) {
    uint32_t w;
    memcpy(&w, &v, 4);
    for (int i = 0; i < 4; ++i) {
      h ^= (w >> (8 * i)) & 0xff;
      h *= 16777619u;
    }
  }
  return h;
}

int main(int argc, char** argv) {
  std::string type = "q4_0";
  uint32_t M = 64, K = 256, seed = 1;
  for (int i = 1; i + 1 < argc; i += 2) {
    std::string a = argv[i];
    if (a == "--type") type = argv[i + 1];
    else if (a == "-m") M = atoi(argv[i + 1]);
    else if (a == "-k") K = atoi(argv[i + 1]);
    else if (a == "--seed") seed = atoi(argv[i + 1]);
  }
  const struct { const char* name; ggml_type t; } formats[] = {
    {"q8_0", GGML_TYPE_Q8_0}, {"q4_0", GGML_TYPE_Q4_0}, {"iq4_nl", GGML_TYPE_IQ4_NL},
    {"mxfp4", GGML_TYPE_MXFP4}, {"q3_k", GGML_TYPE_Q3_K},
  };
  ggml_type wtype = GGML_TYPE_COUNT;
  for (auto& f : formats)
    if (type == f.name)
      wtype = f.t;
  if (wtype == GGML_TYPE_COUNT) {
    fprintf(stderr, "unknown type %s\n", type.c_str());
    return 1;
  }
  const bool q8k = (wtype == GGML_TYPE_Q3_K);
  const ggml_type xtype = q8k ? GGML_TYPE_Q8_K : GGML_TYPE_Q8_0;

  std::mt19937 rng(seed);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  std::vector<float> h_w(size_t(M) * K), h_x(K);
  for (auto& v : h_w) v = dist(rng);
  for (auto& v : h_x) v = dist(rng);

  std::vector<uint8_t> w_blk(M * ggml_row_size(wtype, K)), x_blk(ggml_row_size(xtype, K));
  ggml_get_type_traits(wtype)->from_float_ref(h_w.data(), w_blk.data(), h_w.size());
  if (q8k)
    quantize_row_q8_K_ref(h_x.data(), x_blk.data(), K);
  else
    ggml_get_type_traits(xtype)->from_float_ref(h_x.data(), x_blk.data(), K);
  std::vector<float> x_deq(K);
  if (q8k)
    dequantize_row_q8_K(x_blk.data(), x_deq.data(), K);
  else
    ggml_get_type_traits(xtype)->to_float(x_blk.data(), x_deq.data(), K);

  std::vector<uint16_t> x16;
  tcu_emul::make_x16(wtype, x_deq, x16);
  std::vector<float> y(M);
  tcu_emul::gemv(wtype, w_blk.data(), M, K, x16, y.data());
  printf("EMUL_RESULT type=%s M=%u K=%u seed=%u yhash=%08x\n", type.c_str(), M, K, seed, fnv1a(y));
  return 0;
}
