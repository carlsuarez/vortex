# Notes: DECA on Vortex

One line per point, against DECA (Gerogiannis et al., MICRO 2025). Numbers are from
`roofline/results/` (8 cores, M=1024, K=2048, SimX) unless a line says otherwise.

## Reproduced

- Software decompression bounds compressed GEMV, not memory, down to ~1.6 B/cycle: the scalar and tcu kernels spend 1.4-3.8 instructions per weight and sit far below their memory roofs (DECA: >95% of core instructions decompress).
- Feeding a matrix unit through software unpacking is slower than not using it: the tcu engine is 1.3-2.2x slower than scalar code at 64 B/cycle.
- A near-core decompressor removes the decode cost: 0.81-0.89 instructions per weight, 4.3-5.6x the tcu engine and 2.1-4.3x the scalar engine of the same format at 64 B/cycle.
- One 16-entry LUT plus a per-block scale covers Q4_0 (q-8), IQ4_NL and MXFP4 (E8M0 scale); only the scale decode differs.
- The 3D roofline's three roofs map to Vortex: MEM = the DRAM model's peak, VEC = cores x issue width / instructions per weight, MTX = the TCU (roofline/README.md).

## Adapted

- The decompressor is an LSU load (DCMP.LD: one byte of two 4-bit codes -> two scaled fp16), not DECA's L2-side unit with TEPL launch; there is one per LSU block and no out-of-order launch.
- Output is fp16 into WMMA fragment registers, scaled before the multiply (fp16(LUT[q] * scale), one rounding); DECA writes tile registers for AMX. The engines therefore match each other bit for bit, not ggml's integer dot product.
- The LUT is per-dispatch state in four DCRs (VX_DCR_DCMP_LUT0..3); the scale rides in rs2 as fp32, kept per request in a slot table until the response returns.
- Platform: an 8-core Vortex in SimX with a swept DRAM model (64 to 0.4 B/cycle), not a 56-core Sapphire Rapids with HBM; batch 1 GEMV only.
- Formats: ggml's Q8_0, Q4_0, IQ4_NL, MXFP4, Q4_K, Q3_K, not DECA's BF8/MXFP4 with bitmask sparsity; no sparsity.
- Area is ASAP7 (yosys + OpenSTA, 800 MHz target), not DECA's 7 nm flow: the decompressor adds 2,594 um2 (+7.2%) to a 4-thread core (36,222 -> 38,816 um2 cells) and costs 1.2% Fmax (657.7 -> 649.9 MHz).
- Token matching was first checked by emulating the engines' arithmetic on the host (tokens/, bit-exact against SimX on 16 shapes), then on Vortex through the ggml-vortex backend (below).
- llama.cpp runs on Vortex through an ACCEL backend (ggml-vortex/): weights stay host-side in ggml's layout and are uploaded as planes on first use, activations are quantized on the host per column, and every op but the quantized MUL_MAT runs on the CPU. stories15M's output layer is kept on the CPU (f16), so Vortex covers ~40% of the MACs.

## New

- 3-bit weights: dense 6-bit code pairs cannot all sit inside 32-bit words, so a byte-addressed load cannot read them; DCMP.R3 decodes a field (funct3 = 0..4) of a code word in a register through the same decoders. Q3_K dcmp: 0.86 instructions per weight, 4.21 weights/cycle at 64 B/cycle (5.6x tcu, 4.3x scalar), the fastest kernel there.
- The 3-bit decompressor does not win at low bandwidth: at 0.4 B/cycle Q3_K scalar (0.52 weights/cycle) beats every dcmp engine (0.47-0.49); Q3_K dcmp reaches 53% of peak bandwidth there against 58% for scalar.
- The decoder's input is registered (VX_CFG_DCMP_LATENCY = 3): without it the register path made the multiply the core's critical path (core Fmax 584.9 MHz).
- Token matching: greedy 16 tokens of stories15M with the engines' fp16 arithmetic match ggml's CPU path on 9/10 prompts (Q8_0), 7/10 (Q4_0), 7/10 (IQ4_NL); all 8 differing steps had a top-2 logit gap of 0.004-0.19 against logit shifts of 0.22-0.33 (near-ties).
- End to end on Vortex (SimX, 8 cores, 64 B/cycle): llama-simple's 16 greedy tokens of stories15M match the CPU-only build for Q8_0 (scalar, tcu) and Q4_0 (scalar, tcu, dcmp). Q4_0 dcmp takes 2.47 M cycles per token for Vortex's matrices, 1.57x fewer than Q4_0 scalar and 3.4x fewer than Q4_0 tcu (ggml-vortex/README.md).
- test-backend-ops MUL_MAT on VORTEX0 (m=16 cases): scalar 107/107, tcu 87/87, dcmp 65/65.
- SimX/RTL parity for both instructions is a CI gate (ci/testcases/isa/dcmp.yaml): equal retired instructions, cycles within 0.02-0.23%.

## Caveats

- roofline.csv is one sweep of all 90 runs (2026-12-01); the 2026-11-14 dcmp rows did not reproduce on the newer tree (11% fewer cycles now for q4_0 dcmp at 64 B/cycle; cause not found).
- tokens/s (roofline/results/tokens.md) scales the GEMV sweep by 15.19 M weights per token at 800 MHz; it is an estimate. ggml-vortex/README.md has the measured decode cycles for stories15M, whose small matrices run at 0.71-2.42 weights/cycle against the sweep's 0.82-3.99.
- K-quants need rows of 256; stories15M's 288-wide rows fall back, so Q3_K/Q4_K numbers come from harness shapes only.
