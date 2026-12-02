#include <vx_spawn2.h>
#include <vx_intrinsics.h>
#include "common.h"

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  auto word  = reinterpret_cast<const uint32_t*>(arg->word_addr);
  auto src   = reinterpret_cast<const uint8_t*>(arg->src_addr);
  auto scale = reinterpret_cast<const float*>(arg->scale_addr);
  auto dst   = reinterpret_cast<float*>(arg->dst_addr);
  uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= arg->num_points) {
    return;
  }
  uint32_t w = word[idx];
  float    s = scale[idx];
  float    out[NUM_FIELDS + 1];
  if (arg->mixed) {
    // a load and a register decode in flight together, to contend for the decoders
    out[0] = vx_dcmp_r3<0>(w, s);
    float l0 = vx_dcmp_ld(src + idx, s);
    out[1] = vx_dcmp_r3<1>(w, s);
    out[2] = vx_dcmp_r3<2>(w, s);
    float l1 = vx_dcmp_ld(src + idx, s);
    out[3] = vx_dcmp_r3<3>(w, s);
    out[4] = vx_dcmp_r3<4>(w, s);
    // both loads of the same byte must agree; a NaN pattern fails the host's check
    uint32_t b0, b1;
    __builtin_memcpy(&b0, &l0, sizeof(b0));
    __builtin_memcpy(&b1, &l1, sizeof(b1));
    out[NUM_FIELDS] = (b0 == b1) ? l0 : __builtin_nanf("");
  } else {
    out[0] = vx_dcmp_r3<0>(w, s);
    out[1] = vx_dcmp_r3<1>(w, s);
    out[2] = vx_dcmp_r3<2>(w, s);
    out[3] = vx_dcmp_r3<3>(w, s);
    out[4] = vx_dcmp_r3<4>(w, s);
    out[NUM_FIELDS] = vx_dcmp_ld(src + idx, s);
  }
  for (uint32_t i = 0; i <= NUM_FIELDS; ++i) {
    dst[idx * (NUM_FIELDS + 1) + i] = out[i];
  }
}
