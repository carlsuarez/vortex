# Built as llama.cpp's ggml/src/ggml-vortex, a link to this directory (apply.sh). The qgemv
# host code it shares with the harness sits one level up from the link's target.
get_filename_component(GGML_VORTEX_DIR "${CMAKE_CURRENT_SOURCE_DIR}" REALPATH)
get_filename_component(QGEMV_DIR "${GGML_VORTEX_DIR}" DIRECTORY)

# The Vortex install of a build configured for the kernels' preset (VX_types.h with the DCMP
# DCRs, tensor_cfg.h, libvortex): PKG_CONFIG_PATH=<build>/install/lib/pkgconfig
find_package(PkgConfig REQUIRED)
pkg_check_modules(VORTEX REQUIRED IMPORTED_TARGET vortex-runtime)

ggml_add_backend_library(ggml-vortex
                         ggml-vortex.cpp
                         ${QGEMV_DIR}/host/prepare.cpp
                         ${QGEMV_DIR}/host/repack.cpp
                        )

# ggml's own `..` would resolve through the link to qgemv, so name ggml/src lexically
get_filename_component(GGML_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}" DIRECTORY)
target_include_directories(ggml-vortex PRIVATE ${GGML_SRC_DIR} ${QGEMV_DIR})
target_link_libraries(ggml-vortex PRIVATE PkgConfig::VORTEX)
