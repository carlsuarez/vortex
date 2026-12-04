#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef __cplusplus
extern "C" {
#endif

// Quantized MUL_MAT on a Vortex device through the qgemv kernels. Configured by environment:
//   GGML_VORTEX_KERNEL  path to qgemv's kernel.vxbin (required; without it no device is listed)
//   GGML_VORTEX_ENGINE  scalar (default), tcu or dcmp
GGML_BACKEND_API ggml_backend_t ggml_backend_vortex_init(void);

GGML_BACKEND_API bool ggml_backend_is_vortex(ggml_backend_t backend);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_vortex_reg(void);

#ifdef __cplusplus
}
#endif
