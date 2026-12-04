#!/usr/bin/env bash
# Hook the backend into a llama.cpp checkout (default: ../llama.cpp beside vortex/):
#   apply.sh [LLAMA_DIR]
# It links this directory as ggml/src/ggml-vortex and its header into ggml/include, then adds
# the three registration points every ggml backend has. Re-running it changes nothing.
# Run it in the container (docker/vx): Docker Desktop cannot read links made on a macOS host.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
LLAMA=$(cd "${1:-$HERE/../../../../../llama.cpp}" && pwd)

ln -sfn "$HERE" "$LLAMA/ggml/src/ggml-vortex"
ln -sfn "$HERE/ggml-vortex.h" "$LLAMA/ggml/include/ggml-vortex.h"

# insert LINES after the first line containing ANCHOR, unless FILE already contains MARK
add_after() {  # FILE MARK ANCHOR LINES
    grep -qF "$2" "$1" && return
    python3 - "$1" "$3" "$4" <<'EOF'
import sys
path, anchor, line = sys.argv[1:4]
lines = open(path).read().split('\n')
for i, l in enumerate(lines):
    if anchor in l:
        lines[i + 1:i + 1] = line.split('\n')
        break
else:
    sys.exit(f"{path}: no line with {anchor!r}")
open(path, 'w').write('\n'.join(lines))
EOF
}

add_after "$LLAMA/ggml/CMakeLists.txt" 'option(GGML_VORTEX ' 'option(GGML_ZDNN ' \
    'option(GGML_VORTEX                          "ggml: use Vortex (qgemv kernels)"                OFF)'
add_after "$LLAMA/ggml/CMakeLists.txt" 'include/ggml-vortex.h' '    include/ggml-blas.h' \
    '    include/ggml-vortex.h'
add_after "$LLAMA/ggml/src/CMakeLists.txt" 'ggml_add_backend(Vortex)' 'ggml_add_backend(zDNN)' \
    'ggml_add_backend(Vortex)'
add_after "$LLAMA/ggml/src/ggml-backend-reg.cpp" '#include "ggml-vortex.h"' '#include "ggml-zdnn.h"' \
    $'#endif\n\n#ifdef GGML_USE_VORTEX\n#include "ggml-vortex.h"'
add_after "$LLAMA/ggml/src/ggml-backend-reg.cpp" 'ggml_backend_vortex_reg()' '        register_backend(ggml_backend_zdnn_reg());' \
    $'#endif\n#ifdef GGML_USE_VORTEX\n        register_backend(ggml_backend_vortex_reg());'

echo "ggml-vortex hooked into $LLAMA"
