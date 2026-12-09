# Reproducing the Project 12 results

Every step below was run on a fresh clone of branch `deca` on 2026-12-08, on a
16-core Linux x86-64 machine; the times are from that run. Requirements: Docker and
about 10 GB of disk (toolchain 3.9 GB, image 2.1 GB, both source trees 3.3 GB).
Everything builds and runs in the vortex-deca container (Ubuntu 22.04).

## Setup, once

```bash
mkdir p12 && cd p12
git clone --recursive -b deca https://github.com/carlsuarez/vortex.git
git clone https://github.com/ggml-org/llama.cpp.git && git -C llama.cpp checkout 36a0e2ffc
vortex/docker/setup.sh   # image, container, toolchain into ~/tools, Vortex build
# If the build stops at "spdlog/spdlog.h: No such file" (a parallel-make race upstream), run setup.sh again.
(cd llama.cpp && ../vortex/docker/vx bash -c 'cmake -B build-cpu -DCMAKE_BUILD_TYPE=Release &&
   cmake --build build-cpu -j --target ggml-base llama-quantize llama-simple')
cd vortex                # every command below starts here; docker/vx runs it in vortex/build
```

## Results

| result | command | expected output (time) |
|---|---|---|
| Correctness, all formats and engines | `tests/regression/qgemv/run.sh smoke` | `smoke: 50/50 passed` (2.5 min) |
| SimX/RTL parity | `docker/vx bash -c 'VX_XLEN=32 python3 -m pytest ci -k dcmp'` | 16 passed (5 min) |
| Roofline at 64 B/cycle | `docker/vx bash -c 'BW=2:800 ../tests/regression/qgemv/roofline/sweep.sh rf64.csv'` | 15 PASSED rows, identical to the 64 B/cycle rows of `roofline/results/roofline.csv` (11 min) |
| Roofline, all bandwidths | the same without `BW=2:800`, then `docker/vx python3 ../tests/regression/qgemv/roofline/plot.py rf.csv out/` | 90 PASSED rows and `out/summary.md` (about 1.5 h) |
| Area and Fmax | `docker/vx make -C hw/syn/yosys/dut core PREFIX=on CONFIGS="-DVX_CFG_NUM_THREADS=4 -DVX_CFG_NUM_WARPS=4 -DVX_CFG_EXT_DCMP_ENABLE"`, then again with `PREFIX=off` and without the DCMP flag | `hw/syn/yosys/on_VX_core_top/synth_summary.csv`: 38,815.7 um2, 649.9 MHz; off: 36,221.8 um2, 651.6 MHz (15 min) |
| test-backend-ops | backend block below, then `test-backend-ops` once per `GGML_VORTEX_ENGINE` | 107/107, 87/87, 65/65 passed for scalar, tcu, dcmp (21 min with the builds) |
| llama.cpp end to end | backend block below, then `llama-simple` | the CPU build's 16 tokens, and a `VXGGML_RESULT` line whose cycles give 2.22 M per token for Q4_0 dcmp (15-27 min per run) |

## Backend block (llama.cpp on Vortex, 8 cores at 64 B/cycle)

```bash
docker/vx ../tests/regression/qgemv/ggml-vortex/apply.sh
(cd ../llama.cpp && PKG_CONFIG_PATH=$PWD/../vortex/build/install/lib/pkgconfig ../vortex/docker/vx bash -c \
  'cmake -B build-vx -DCMAKE_BUILD_TYPE=Release -DGGML_VORTEX=ON && cmake --build build-vx -j --target llama-simple test-backend-ops')
docker/vx bash -c 'source ../tests/regression/qgemv/configs.sh
  cfg="$QDEC_DCMP -DVX_CFG_NUM_CORES=8 -DVX_CFG_L2_ENABLE -DVX_CFG_CP_LLC_CLIENT=0 -DVX_CFG_PLATFORM_MEMORY_NUM_BANKS=2 -DVX_CFG_PLATFORM_MEMORY_DATA_RATE=800 -DPERF_ENABLE"
  make -s -C tests/regression/qgemv clean && CONFIGS="$cfg" make -s -C tests/regression/qgemv && CONFIGS="$cfg" make -s -C tests/regression/qgemv runtime-simx'
cd ../llama.cpp
export LD_LIBRARY_PATH=$PWD/../vortex/build/sw/runtime VORTEX_DRIVER=simx GGML_VORTEX_ENGINE=dcmp \
       GGML_VORTEX_KERNEL=$PWD/../vortex/build/tests/regression/qgemv/kernel.vxbin
../vortex/docker/vx build-vx/bin/test-backend-ops -b VORTEX0 -o MUL_MAT -p 'type_a=(q8_0|q4_0|iq4_nl|mxfp4|q4_K|q3_K),type_b=f32,m=16,'
mkdir -p models && curl -L -o models/stories15M.gguf https://huggingface.co/ggml-org/models/resolve/499bc8821c6b12b4e53c5bffcb21ec206f212d81/tinyllamas/stories15M.gguf
../vortex/docker/vx build-cpu/bin/llama-quantize --pure --output-tensor-type f16 models/stories15M.gguf models/stories15M-Q4_0-f16out.gguf Q4_0
../vortex/docker/vx build-cpu/bin/llama-simple -m models/stories15M-Q4_0-f16out.gguf -n 16 "Once upon a time"   # CPU tokens
../vortex/docker/vx build-vx/bin/llama-simple -m models/stories15M-Q4_0-f16out.gguf -n 16 "Once upon a time"    # Vortex, 15-27 min
```

Set `GGML_VORTEX_ENGINE` to `scalar`, `tcu` or `dcmp`, and quantize to `Q8_0` instead of
`Q4_0`, for the other rows of ggml-vortex/README.md's table.
