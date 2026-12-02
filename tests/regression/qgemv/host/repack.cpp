#include "repack.h"
#include <string.h>
#include <ggml.h>

// The formats that pair one fp16 scale with a run of quant bytes split the same way
template <typename Block, typename Q>
static void split_blocks(const Block* src, size_t nblocks, Q* qs, uint16_t* d) {
  const size_t qk = sizeof(src->qs);
  for (size_t b = 0; b < nblocks; ++b) {
    d[b] = src[b].d;
    memcpy(qs + qk * b, src[b].qs, qk);
  }
}

void repack_q8_0(const Q8_Block* src, size_t nblocks, int8_t* qs, uint16_t* d) {
  split_blocks(src, nblocks, qs, d);
}

void repack_q4_0(const Q4_Block* src, size_t nblocks, uint8_t* qs, uint16_t* d) {
  split_blocks(src, nblocks, qs, d);
}

void repack_iq4_nl(const IQ4NL_Block* src, size_t nblocks, uint8_t* qs, uint16_t* d) {
  split_blocks(src, nblocks, qs, d);
}

void repack_mxfp4(const MXFP4_Block* src, size_t nblocks, uint8_t* qs, uint8_t* e) {
  const size_t qk = sizeof(src->qs);
  for (size_t b = 0; b < nblocks; ++b) {
    e[b] = src[b].e;
    memcpy(qs + qk * b, src[b].qs, qk);
  }
}

void repack_q4_k(const Q4K_Block* src, size_t nblocks, uint8_t* qs, Q4K_Scales* s) {
  const size_t qk = sizeof(src->qs);
  for (size_t b = 0; b < nblocks; ++b) {
    s[b].d = src[b].d;
    s[b].dmin = src[b].dmin;
    memcpy(s[b].scales, src[b].scales, sizeof(s[b].scales));
    memcpy(qs + qk * b, src[b].qs, qk);
  }
}

void repack_q3_k(const Q3K_Block* src, size_t nblocks, uint8_t* qs, Q3K_Meta* meta) {
  const size_t qk = sizeof(src->qs);
  for (size_t b = 0; b < nblocks; ++b) {
    memcpy(meta[b].hmask, src[b].hmask, sizeof(meta[b].hmask));
    memcpy(meta[b].scales, src[b].scales, sizeof(meta[b].scales));
    meta[b].d = src[b].d;
    memcpy(qs + qk * b, src[b].qs, qk);
  }
}

// The Q3_K weight at position i of a block, as a 3-bit code (q + 4): qs holds the low two
// bits, hmask the third (blocks.h).
static uint32_t q3k_code(const Q3K_Block& b, uint32_t i) {
  const uint32_t half = i / 128, j = i % 128, shift = 2 * (j / 32), l = j % 32;
  const uint32_t q2 = (b.qs[32 * half + l] >> shift) & 3;
  const uint32_t hi = (b.hmask[l] >> (4 * half + j / 32)) & 1;
  return q2 | (hi << 2);
}

void repack_q3_k_dcmp(const Q3K_Block* src, uint32_t M, uint32_t K, uint32_t* codes,
                      uint8_t* scales, uint16_t* d) {
  const uint32_t nb = K / 256, recs = K / Q3K_REC_WEIGHTS;
  memset(codes, 0, size_t(M) * 2 * recs * Q3K_REC_WORDS * sizeof(uint32_t));
  memset(scales, 0, size_t(M) * recs * 3);
  for (uint32_t m = 0; m < M; ++m) {
    for (uint32_t k = 0; k < K; ++k) {
      const Q3K_Block& b = src[size_t(m) * nb + k / 256];
      const uint32_t i = k % 256;
      // a tile's 8 weights are 4 register pairs, dealt to the two lanes in turn: lane h takes
      // pairs h and h + 2, the two units (registers) of its tile
      const uint32_t kk = k % 8, pair = kk / 2, half = pair % 2, unit_in_tile = pair / 2, m_in_unit = kk % 2;
      const uint32_t rec = k / Q3K_REC_WEIGHTS, tile = (k % Q3K_REC_WEIGHTS) / 8;
      const uint32_t unit = 2 * tile + unit_in_tile; // 0..15
      uint32_t* w = codes + ((size_t(m) * 2 + half) * recs + rec) * Q3K_REC_WORDS;
      const uint32_t code = q3k_code(b, i); // 3 bits, in the unit's low or high half
      const uint32_t bits = code << (3 * m_in_unit); // within the unit's 6 bits
      if (unit < 15) {
        w[unit / 5] |= bits << (6 * (unit % 5));
      } else {
        for (uint32_t w_i = 0; w_i < 3; ++w_i)
          w[w_i] |= ((bits >> (2 * w_i)) & 3) << 30;
      }
    }
    for (uint32_t b = 0; b < nb; ++b) {
      const Q3K_Block& blk = src[size_t(m) * nb + b];
      d[size_t(m) * nb + b] = blk.d;
      for (uint32_t si = 0; si < 16; ++si) {
        // the sub-block's scale as 6 raw bits, in its record's 24 (blocks.h)
        const uint32_t raw = uint32_t(get_scale_k3(int(si), blk.scales) + 32) & 63;
        const uint32_t rec = b * 4 + si / 4, shift = 6 * (si % 4);
        uint8_t* sc = scales + (size_t(m) * recs + rec) * 3;
        uint32_t v = uint32_t(sc[0]) | (uint32_t(sc[1]) << 8) | (uint32_t(sc[2]) << 16);
        v |= raw << shift;
        sc[0] = uint8_t(v);
        sc[1] = uint8_t(v >> 8);
        sc[2] = uint8_t(v >> 16);
      }
    }
  }
}

void repack_q8_0_act(const Q8_Block* src, size_t nblocks, int8_t* qs, float* d) {
  const size_t qk = sizeof(src->qs);
  for (size_t b = 0; b < nblocks; ++b) {
    d[b] = ggml_fp16_to_fp32(src[b].d);
    memcpy(qs + qk * b, src[b].qs, qk);
  }
}

void repack_q8_k_act(const Q8K_Block* src, size_t nblocks, int8_t* qs, float* d,
                     int16_t* bsums) {
  const size_t qk = sizeof(src->qs);
  const size_t ns = sizeof(src->bsums) / sizeof(src->bsums[0]);
  for (size_t b = 0; b < nblocks; ++b) {
    d[b] = src[b].d;
    memcpy(qs + qk * b, src[b].qs, qk);
    memcpy(bsums + ns * b, src[b].bsums, sizeof(src->bsums));
  }
}
