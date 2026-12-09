# ggml-vortex

A ggml backend that runs llama.cpp's quantized MUL_MATs on Vortex with qgemv's kernels (`../kernel.cpp`). It shares the host-side plane layout with the harness through `../host/prepare.h`, so a kernel sees the same inputs from either.

- **Device.** `VORTEX0`, an ACCEL device. llama.cpp puts the weights of the ops it supports in this backend's buffer, with no `-ngl`, and the scheduler runs every other op on the CPU.
- **Weights.** The buffer is host memory in ggml's layout, so the CPU can still read it. Each weight's device planes are built and uploaded on its first MUL_MAT and kept while the model is loaded.
- **Activations.** Quantized on the host the way ggml's CPU reference does it (Q8_0, or Q8_K for the K-quants), then one GEMV launch per column.
- **Supported.** A 2D contiguous weight of a format that has a kernel for the engine, times f32 activations. Other MUL_MATs fall back to the CPU. These are 3D weights, f16 activations, q4_K on tcu/dcmp, and q8_0 on dcmp.

## Build

Run everything in the container. `llama.cpp` sits beside `vortex/`, and BUILD is a Vortex build configured with `../configs.sh`'s `QDEC_DCMP` preset.

```sh
docker/vx tests/regression/qgemv/ggml-vortex/apply.sh          # links the backend into ../llama.cpp
docker/vx bash -c 'cd BUILD && make install'                   # VX_types.h with the DCMP DCRs
cd ../llama.cpp
PKG_CONFIG_PATH=BUILD/install/lib/pkgconfig ../vortex/docker/vx bash -c \
  'cmake -B build-vx -DCMAKE_BUILD_TYPE=Release -DGGML_VORTEX=ON && cmake --build build-vx -j --target llama-simple test-backend-ops'
```

The kernel and the SimX driver are built for one configuration through qgemv's Makefile, for example the roofline's:

```sh
cfg="$QDEC_DCMP -DVX_CFG_NUM_CORES=8 -DVX_CFG_L2_ENABLE -DVX_CFG_CP_LLC_CLIENT=0 -DVX_CFG_PLATFORM_MEMORY_NUM_BANKS=2 -DVX_CFG_PLATFORM_MEMORY_DATA_RATE=800 -DPERF_ENABLE"
CONFIGS="$cfg" make -C tests/regression/qgemv && CONFIGS="$cfg" make -C tests/regression/qgemv runtime-simx
```

## Run

```sh
export LD_LIBRARY_PATH=BUILD/sw/runtime VORTEX_DRIVER=simx \
       GGML_VORTEX_KERNEL=BUILD/tests/regression/qgemv/kernel.vxbin GGML_VORTEX_ENGINE=dcmp   # scalar|tcu|dcmp
../vortex/docker/vx build-vx/bin/test-backend-ops -b VORTEX0 -o MUL_MAT -p 'type_a=(q8_0|q4_0|iq4_nl|mxfp4|q4_K|q3_K),type_b=f32,m=16,'
../vortex/docker/vx build-vx/bin/llama-simple -m models/stories15M-Q4_0-f16out.gguf -n 16 "Once upon a time"
```

Without `GGML_VORTEX_KERNEL` no device is listed, and the build runs on the CPU alone.

On exit the backend prints `VXGGML_RESULT engine= graphs= mul_mats= launches= weights= cycles=` and the device's perf report to stderr. `cycles` sums each launch's slowest core. `GGML_VORTEX_VERBOSE=1` adds one `VXGGML_GRAPH` line per graph.

The `m=16` filter keeps `test-backend-ops` to minutes. The full MUL_MAT list has shapes with millions of rows, which take hours in SimX.

## Results

These runs used the 8-core roofline configuration above (64 B/cycle).

**test-backend-ops**, `m=16` cases:

| engine | passed |
|---|---|
| scalar | 107/107 |
| tcu | 87/87 |
| dcmp | 65/65 |

**llama-simple, stories15M, 16 greedy tokens of "Once upon a time".** Every run matches the CPU-only build token for token. llama-quantize keeps `output.weight` at Q8_0 for Q4_0, since 288 is not a multiple of 256, so the models were quantized with `--output-tensor-type f16`. That keeps the output layer on the CPU in every run, and Vortex runs the same 42 matrices (5.97 M weights per token, about 40% of the model's MACs).

| model | engine | weights/cycle | cycles per token | tokens/s at 800 MHz (Vortex part) |
|---|---|---|---|---|
| Q4_0 | dcmp | 2.69 | 2.22 M | 360 |
| Q8_0 | scalar | 1.91 | 3.12 M | 256 |
| Q4_0 | scalar | 1.54 | 3.87 M | 207 |
| Q8_0 | tcu | 0.80 | 7.46 M | 107 |
| Q4_0 | tcu | 0.71 | 8.43 M | 95 |

Each run made 828 launches over 116.8 M weights: the 5-token prompt, then 15 decode steps. Cycles per token is total cycles × 5.97 M / 116.8 M. The rates sit below the roofline's (q4_0 dcmp: 3.99 weights/cycle at M=1024, K=2048) because stories15M's 288-row matrices leave each launch's fixed cost a larger share.

Numbers are from a fresh clone of commit 3c80d27bd (2026-12-08); an earlier local build gave 2.47 M for Q4_0 dcmp and the same other rows within 0.5%. A 16-token run takes 15 to 27 min of SimX wall time on a 16-core machine (1 to 2 h with five runs sharing a laptop).
