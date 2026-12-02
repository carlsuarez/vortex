#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

// Fields of a word per thread, and the DCMP.LD bytes each thread also decodes
#define NUM_FIELDS 5

typedef struct {
  uint32_t num_points;
  uint32_t mixed;      // 1: interleave DCMP.LD and DCMP.R3 in one loop
  uint64_t word_addr;  // uint32_t [num_points]
  uint64_t src_addr;   // uint8_t [num_points], DCMP.LD bytes
  uint64_t scale_addr; // float [num_points]
  uint64_t dst_addr;   // uint32_t [num_points * (NUM_FIELDS + 1)]: DCMP.R3 x 5, DCMP.LD
} kernel_arg_t;

#endif
