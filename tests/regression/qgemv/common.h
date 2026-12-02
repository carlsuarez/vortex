#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

// y = W x, with W and x as planes (host/repack.h)
typedef struct {
  uint64_t w_qs_addr;  // int8 [M][K] (Q8_0) or nibble pairs [M][K/2] (4-bit formats);
                       // Q3_K tcu/dcmp: code words, see blocks.h
  uint64_t w_d_addr;   // scales [M][K/32]: fp16 bits, or E8M0 bytes for MXFP4;
                       // Q4K_Scales [M][K/256] for Q4_K; Q3_K tcu/dcmp: fp16 d [M][K/256]
  uint64_t x_qs_addr;  // int8 [K]
  uint64_t x_d_addr;   // fp32 [K/32] (Q8_0), or [K/256] (Q8_K, for K-quant weights)
  uint64_t x_bsums_addr;  // int16 [K/16], Q8_K only: sums of each 16 activation quants
  uint64_t x16_addr;   // fp16 [K], tcu/dcmp engines: the dequantized activations, with each
                       // 32-block of a 4-bit format interleaved as (j, j+16) to pair a byte's nibbles
  uint64_t y_addr;     // fp32 [M]
  uint32_t M;
  uint32_t K;
  uint64_t w_sc_addr;  // Q3_K tcu/dcmp: packed sub-block scales, 3 B per record per row
} kernel_arg_t;

#endif
