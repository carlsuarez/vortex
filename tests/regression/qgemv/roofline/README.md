# qgemv roofline

This directory holds the measured roofline for the quantized GEMV kernels: every weight format and decode engine, swept across DRAM bandwidth on 8 cores in SimX.

- `sweep.sh` runs the sweep and writes a CSV (`ONLY` restricts it to some formats and engines).
- `plot.py` turns one or more CSVs into the two figures and `summary.md`.
- `tokens.py` turns them into a decode-rate estimate (`results/tokens.md`).
- `results/` holds the data and figures from the runs described below.

## Setup

| | |
|---|---|
| Shape | y = W x, M = 1024 rows, K = 2048 (2 M weights) |
| Machine | 8 cores, 4 warps x 4 threads each, issue width 1, L2 on |
| Preset | `QDEC_DCMP` from `../configs.sh` (TCU fp16, Zfhmin, DCMP), so all engines run on the same hardware |
| Bandwidth | 1-2 HBM2 channels; `DATA_RATE` swept from 800 down to 10 |

Two simulator details matter for the bandwidth numbers:

- **Peak bandwidth.** `VX_CFG_PLATFORM_MEMORY_PEAK_BW` does not change SimX timing. The DRAM model's peak is `NUM_BANKS x 16 B x DATA_RATE / 400` bytes per core cycle, so it is set through `NUM_BANKS` and `DATA_RATE`.
- **Upload traffic.** `VX_CFG_CP_LLC_CLIENT=0` keeps the host's weight upload out of the timed DRAM model. With the command processor on the L2 (the default), the upload is charged to the kernel and roughly doubles its DRAM traffic.

Throughput is weights per core cycle, M·K / cycles. Every run checks its output against ggml's reference.

## Engines

| engine | how a weight reaches the multiply |
|---|---|
| scalar | integer dot product against int8 activations (Q8_0 / Q8_K), with the scale applied per block, as in ggml's CPU kernels |
| tcu | the weight is decoded in software to fp16, scaled, then multiplied on the tensor core (WMMA, 8x4x8 tiles) |
| dcmp | the same as tcu, but the hardware decoder replaces the software decode: for the 4-bit formats one `DCMP.LD` loads a byte and returns its two scaled fp16 weights; for Q3_K, whose dense 3-bit codes are not byte-aligned, `DCMP.R3` decodes a field of a code word the kernel loaded (`blocks.h` has the layout) |

## Results

![roofline](results/roofline.png)

![throughput vs bandwidth](results/bandwidth.png)

`results/roofline.csv` is one run of the full sweep, 2026-12-01: 15 format/engine pairs at 6 bandwidths, 90 runs, all `PASSED!`. Vortex was at 4f5297d5e on `deca` plus the uncommitted DCMP.R3/Q3_K work (3-cycle decoder, `VX_CFG_DCMP_LATENCY`), and llama.cpp at 36a0e2ffc. It replaces an earlier merge of the 2026-11-14 sweep with 2026-12-01 dcmp and Q3_K rows. Against that merge, the dcmp and Q3_K rows are identical, and the older scalar/tcu rows moved by at most 3.4% in cycles (q8_0 scalar at 0.8 B/cycle) and 0.02 weights/cycle in the table below. The 2026-11-14 dcmp rows did not reproduce on the newer tree (q4_0 dcmp at 64 B/cycle: 4.6% fewer instructions and 11% fewer cycles now); the cause was not found.

Throughput in weights per cycle (higher is better). The best result at each bandwidth is in bold.

| format | engine | instrs/weight | 64 B/c | 6.4 B/c | 3.2 B/c | 1.6 B/c | 0.8 B/c | 0.4 B/c |
|---|---|---|---|---|---|---|---|---|
| q8_0 | scalar | 1.40 | 2.38 | 2.08 | 1.66 | 0.96 | 0.48 | 0.25 |
| q4_0 | scalar | 1.80 | 1.90 | 1.82 | 1.69 | 1.36 | 0.80 | 0.41 |
| iq4_nl | scalar | 2.05 | 1.67 | 1.59 | 1.50 | 1.26 | 0.79 | 0.41 |
| mxfp4 | scalar | 1.94 | 1.78 | 1.71 | 1.59 | 1.34 | 0.85 | 0.45 |
| q4_k | scalar | 1.53 | 2.23 | 2.11 | 1.89 | 1.41 | 0.80 | 0.40 |
| q3_k | scalar | 3.54 | 0.98 | 0.96 | 0.93 | 0.88 | 0.75 | **0.52** |
| q8_0 | tcu | 2.44 | 1.06 | 1.04 | 0.98 | 0.78 | 0.47 | 0.24 |
| q4_0 | tcu | 2.81 | 0.94 | 0.92 | 0.90 | 0.83 | 0.66 | 0.41 |
| iq4_nl | tcu | 3.15 | 0.84 | 0.83 | 0.80 | 0.75 | 0.61 | 0.39 |
| mxfp4 | tcu | 3.26 | 0.82 | 0.81 | 0.79 | 0.74 | 0.63 | 0.42 |
| q3_k | tcu | 3.81 | 0.75 | 0.73 | 0.70 | 0.67 | 0.55 | 0.37 |
| q4_0 | dcmp | 0.81 | 3.99 | **3.56** | 2.83 | 1.71 | 0.93 | 0.47 |
| iq4_nl | dcmp | 0.81 | 3.98 | 3.55 | 2.70 | 1.67 | 0.92 | 0.47 |
| mxfp4 | dcmp | 0.89 | 3.66 | 3.37 | 2.77 | **1.74** | **1.00** | 0.49 |
| q3_k | dcmp | 0.86 | **4.21** | 3.55 | **2.87** | 1.68 | 0.91 | 0.47 |

Fastest kernel at each bandwidth, and its measured DRAM traffic as a share of peak:

| peak B/cycle | fastest | weights/cycle | DRAM use |
|---|---|---|---|
| 64 | q3_k dcmp | 4.21 | 3% |
| 6.4 | q4_0 dcmp | 3.56 | 32% |
| 3.2 | q3_k dcmp | 2.87 | 41% |
| 1.6 | mxfp4 dcmp | 1.74 | 59% |
| 0.8 | mxfp4 dcmp | 1.00 | 68% |
| 0.4 | q3_k scalar | 0.52 | 58% |

`results/tokens.md` scales these to a decode rate.

## Findings

1. **Software decode is the bottleneck down to about 1.6 B/cycle.** Above that, every scalar and tcu kernel sits far below its memory roof: the scalar 4-bit kernels top out at 1.7-2.2 weights/cycle at any bandwidth, and q8_0 (2.38 at 64 B/cycle) beats them because it decodes more cheaply.

2. **Software decode makes the tensor core slower than scalar code.** The tcu engine spends 2.4-3.8 instructions per weight decoding, and at 64 B/cycle it is 1.3-2.2x slower than the scalar engine of the same format (1.3x for q3_k, 2.0-2.2x for the rest).

3. **The decompressor removes the decode cost.** It brings the tcu engine's 2.4-3.8 instructions per weight down to 0.81-0.89. At 64 B/cycle that makes dcmp 4.3-5.6x the tcu engine and 2.1-4.3x the scalar engine of the same format, and dcmp is the fastest engine of all from 64 down to 0.8 B/cycle.

4. **Q3_K needs a different instruction.** Two 3-bit codes are 6 bits, and 6-bit fields cannot be dense in 32-bit words without some straddling (unit 15 of a record), so `DCMP.LD`'s byte interface does not fit. `DCMP.R3` takes the code word from a register, which makes q3_k the fastest engine at high bandwidth (4.21 weights/cycle at 64 B/cycle): 5.6x its tcu engine.

5. **At low bandwidth the memory roof decides, and the 3-bit decompressor does not carry its lead there.** At 0.8 B/cycle mxfp4 dcmp (1.00) edges out q3_k dcmp (0.91). At 0.4 B/cycle every engine is memory bound: the fastest is q3_k's *scalar* kernel (0.52 weights/cycle), ahead of every dcmp engine (0.47-0.49). q3_k's dcmp kernel reaches only 53% of peak bandwidth there, against 58% for its scalar kernel and 66-68% for the other dcmp kernels, so its smaller size (19% fewer bytes than mxfp4, 24% fewer than q4_0) is not enough to win. That regime is the crossover DECA targets; finding 4 of the first version of this README predicted a 3-bit dcmp would extend the lead into it, and it does not.

6. **The fastest kernel at each bandwidth uses 3-68% of peak**, and every kernel uses 45-68% at 0.4 B/cycle. The rest is presumably DRAM-model efficiency and limits on requests in flight; this was not investigated further.

## Kernel fixes made for this sweep

The first 8-core sweep showed dcmp slower than scalar. Its memory counters showed more DRAM writes than reads, which a GEMV should never do. There were three causes:

- **Register spills in the tcu/dcmp kernels.** They held a scale and two offsets for each of the 8 A-fragment registers (24 values). These spilled to the stack every block, and with an 8-core write-through L1 the spill stores went to DRAM. A lane's 8 registers cover only 4 weight rows, in K-adjacent pairs, so the kernel now keeps one scale and one row pointer per pair. It checks that layout at startup and poisons its output if the layout differs.
- **The DCMP.LD tile loop is no longer unrolled.** DCMP.LD has no address immediate, so each load needs its own address register, and the 4× unroll ran out of integer registers.
- **The tcu engine packs fp16 pairs with bit casts** instead of a `memcpy` through the stack. This makes the software-decode baseline fair.

Together these took q4_0 dcmp from 1.54 to 0.85 instructions per weight. The earlier 4- and 8-core scalar sweeps (L2 with the command processor on it) are superseded by this one: they included the upload traffic.

## Reproduce

Run these inside the container (`docker/vx`), from a configured build directory:

```sh
../tests/regression/qgemv/roofline/sweep.sh roofline.csv   # ~1.5 h; knobs: CORES, BW, M, K
python3 ../tests/regression/qgemv/roofline/plot.py roofline.csv out/
```
