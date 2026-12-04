// ggml backend for quantized MUL_MAT on Vortex, through qgemv's kernel.vxbin.
//
// The device is an ACCEL device: llama.cpp puts the weights of the ops it supports in this
// backend's buffer type, and the scheduler runs everything else on the CPU. That buffer is host
// memory in ggml's layout, so the CPU can still read it; each weight's device planes
// (host/repack.h) are built and uploaded on its first MUL_MAT and kept while the buffer lives.
// Activations are quantized on the host as ggml's CPU path does, one column per GEMV launch.

#include "ggml-vortex.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#include <vortex2.h>
#include <VX_types.h>
#include <tensor_cfg.h>

#include "common.h"
#include "host/prepare.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#define VX_CHECK(expr)                                                                   \
    do {                                                                                 \
        vx_result_t r_ = (expr);                                                         \
        if (r_ != VX_SUCCESS) {                                                          \
            GGML_ABORT("ggml-vortex: %s failed: %s", #expr, vx_result_string(r_));      \
        }                                                                                \
    } while (0)

// Environment, read once
struct vx_config {
    std::string  kernel_path;
    qgemv_engine engine = qgemv_engine::scalar;
    bool         valid  = false;
};

static const vx_config & vx_cfg() {
    static const vx_config cfg = [] {
        vx_config c;
        const char * path = getenv("GGML_VORTEX_KERNEL");
        if (path == nullptr || *path == '\0') {
            return c;
        }
        c.kernel_path = path;
        const char * engine = getenv("GGML_VORTEX_ENGINE");
        if (engine != nullptr && !qgemv_parse_engine(engine, &c.engine)) {
            GGML_LOG_ERROR("ggml-vortex: GGML_VORTEX_ENGINE=%s is not scalar, tcu or dcmp\n", engine);
            return c;
        }
        c.valid = true;
        return c;
    }();
    return cfg;
}

// A device allocation with its address
struct vx_alloc {
    vx_buffer_h buf  = nullptr;
    uint64_t    addr = 0;
    size_t      size = 0;

    vx_alloc() = default;
    vx_alloc(const vx_alloc &) = delete;
    vx_alloc & operator=(const vx_alloc &) = delete;
    ~vx_alloc() { release(); }

    void release() {
        if (buf != nullptr) {
            vx_buffer_release(buf);
        }
        buf  = nullptr;
        addr = 0;
        size = 0;
    }

    void create(vx_device_h dev, size_t bytes, uint32_t flags) {
        release();
        VX_CHECK(vx_buffer_create(dev, bytes, flags, &buf));
        VX_CHECK(vx_buffer_address(buf, &addr));
        size = bytes;
    }

    // scratch that only grows
    void reserve(vx_device_h dev, size_t bytes, uint32_t flags) {
        if (bytes > size) {
            create(dev, bytes, flags);
        }
    }
};

// One device per process, opened on first use: a simulator is slow to start, and it needs the
// kernel module before anything can run
struct vx_device_state {
    vx_device_h device = nullptr;
    vx_queue_h  queue  = nullptr;
    vx_module_h module = nullptr;
    std::unordered_map<std::string, vx_kernel_h> kernels;
    uint32_t num_threads = 0;
    uint32_t num_cores   = 0;
    ggml_type lut_type   = GGML_TYPE_COUNT;  // the weight type whose LUT the DCMP DCRs hold

    // activation and result scratch, reused by every launch
    vx_alloc x_qs, x_d, x_bsums, x16, y;
    qgemv_acts           acts;
    std::vector<uint8_t> x_blk;
    std::vector<float>   y_host;
    std::vector<uint64_t> cycles0, cycles1;
    bool cycles_ok = true;
};

static vx_device_state & vx_dev() {
    static vx_device_state s;
    if (s.device == nullptr) {
        const vx_config & cfg = vx_cfg();
        GGML_ASSERT(cfg.valid);
        VX_CHECK(vx_device_open(0, &s.device));
        vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
        VX_CHECK(vx_queue_create(s.device, &qi, &s.queue));
        VX_CHECK(vx_module_load_file(s.device, cfg.kernel_path.c_str(), &s.module));
        uint64_t v = 0;
        VX_CHECK(vx_device_query(s.device, VX_CAPS_NUM_THREADS, &v));
        s.num_threads = uint32_t(v);
        VX_CHECK(vx_device_query(s.device, VX_CAPS_NUM_CORES, &v));
        s.num_cores = uint32_t(v);
        GGML_LOG_INFO("ggml-vortex: %u cores x %u threads, engine %s, kernels %s\n", s.num_cores,
                      s.num_threads, qgemv_engine_name(cfg.engine), cfg.kernel_path.c_str());
    }
    return s;
}

static vx_kernel_h vx_kernel(vx_device_state & s, const char * name) {
    auto it = s.kernels.find(name);
    if (it != s.kernels.end()) {
        return it->second;
    }
    vx_kernel_h k = nullptr;
    if (vx_module_get_kernel(s.module, name, &k) != VX_SUCCESS) {
        GGML_ABORT("ggml-vortex: no kernel '%s' in %s (built under other CONFIGS?)", name,
                   vx_cfg().kernel_path.c_str());
    }
    s.kernels.emplace(name, k);
    return k;
}

// Rows per warp of the tcu and dcmp engines: one WMMA tile of fp16 x fp16 -> fp32
static uint32_t vx_tile_m(uint32_t nt) {
    using namespace vortex::tensor;
    switch (nt) {
        case 4: return wmma_config_t<4, fp16, fp32>::tileM;
        case 8: return wmma_config_t<8, fp16, fp32>::tileM;
        default: GGML_ABORT("ggml-vortex: no WMMA tile for %u threads per warp", nt);
    }
}

// Each core's cycle counter; the slowest core's delta over a launch is the launch's cycles
static bool vx_read_cycles(vx_device_state & s, std::vector<uint64_t> & out) {
    out.resize(s.num_cores);
    for (uint32_t c = 0; c < s.num_cores; ++c) {
        if (vx_device_mpm_query(s.device, 0, VX_CSR_MCYCLE, c, &out[c]) != VX_SUCCESS) {
            return false;
        }
    }
    return true;
}

// A weight's planes on the device
struct vx_weight_planes {
    vx_alloc qs, d, sc;
};

static std::unique_ptr<vx_weight_planes> vx_upload_weights(vx_device_state & s, const ggml_tensor * w) {
    const qgemv_engine e = vx_cfg().engine;
    qgemv_weights host;
    qgemv_repack_weights(w->type, e, w->data, uint32_t(w->ne[1]), uint32_t(w->ne[0]), host);
    auto planes = std::make_unique<vx_weight_planes>();
    auto put = [&](vx_alloc & a, const std::vector<uint8_t> & v) {
        if (v.empty()) {
            return;
        }
        a.create(s.device, v.size(), VX_MEM_READ);
        VX_CHECK(vx_enqueue_write(s.queue, a.buf, 0, v.data(), v.size(), 0, nullptr, nullptr));
    };
    put(planes->qs, host.qs);
    put(planes->d, host.d);
    put(planes->sc, host.sc);
    // the writes read the host vectors when they run
    VX_CHECK(vx_queue_finish(s.queue, VX_TIMEOUT_INFINITE));
    return planes;
}

//
// buffer
//

struct vx_buffer_context {
    void * data = nullptr;
    size_t size = 0;
    // device planes of the weights used so far, by tensor
    std::unordered_map<const ggml_tensor *, std::unique_ptr<vx_weight_planes>> planes;

    ~vx_buffer_context() { ggml_aligned_free(data, size); }
};

static void vx_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    delete (vx_buffer_context *) buffer->context;
}

static void * vx_buffer_get_base(ggml_backend_buffer_t buffer) {
    return ((vx_buffer_context *) buffer->context)->data;
}

static void vx_buffer_forget(ggml_backend_buffer_t buffer, const ggml_tensor * tensor) {
    auto * ctx = (vx_buffer_context *) buffer->context;
    ctx->planes.erase(tensor);
    if (tensor->view_src != nullptr) {
        ctx->planes.erase(tensor->view_src);
    }
}

static void vx_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value,
                                    size_t offset, size_t size) {
    memset((char *) tensor->data + offset, value, size);
    vx_buffer_forget(buffer, tensor);
}

static void vx_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data,
                                 size_t offset, size_t size) {
    memcpy((char *) tensor->data + offset, data, size);
    vx_buffer_forget(buffer, tensor);
}

static void vx_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data,
                                 size_t offset, size_t size) {
    memcpy(data, (const char *) tensor->data + offset, size);
    GGML_UNUSED(buffer);
}

static bool vx_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    if (!ggml_backend_buffer_is_host(src->buffer)) {
        return false;
    }
    memcpy(dst->data, src->data, ggml_nbytes(src));
    vx_buffer_forget(buffer, dst);
    return true;
}

static void vx_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    auto * ctx = (vx_buffer_context *) buffer->context;
    memset(ctx->data, value, ctx->size);
    ctx->planes.clear();
}

static const ggml_backend_buffer_i vx_buffer_i = {
    /* .free_buffer     = */ vx_buffer_free_buffer,
    /* .get_base        = */ vx_buffer_get_base,
    /* .init_tensor     = */ NULL,
    /* .memset_tensor   = */ vx_buffer_memset_tensor,
    /* .set_tensor      = */ vx_buffer_set_tensor,
    /* .get_tensor      = */ vx_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ vx_buffer_cpy_tensor,
    /* .clear           = */ vx_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

static const char * vx_buft_get_name(ggml_backend_buffer_type_t buft) {
    return "VORTEX";
    GGML_UNUSED(buft);
}

static ggml_backend_buffer_t vx_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    auto * ctx = new vx_buffer_context;
    ctx->size = std::max<size_t>(size, 64);
    ctx->data = ggml_aligned_malloc(ctx->size);
    if (ctx->data == nullptr) {
        GGML_LOG_ERROR("ggml-vortex: failed to allocate %zu bytes\n", size);
        delete ctx;
        return nullptr;
    }
    return ggml_backend_buffer_init(buft, vx_buffer_i, ctx, size);
}

static size_t vx_buft_get_alignment(ggml_backend_buffer_type_t buft) {
    return 64;
    GGML_UNUSED(buft);
}

static bool vx_buft_is_host(ggml_backend_buffer_type_t buft) {
    return true;
    GGML_UNUSED(buft);
}

static ggml_backend_dev_t vx_reg_get_device(ggml_backend_reg_t reg, size_t index);

static ggml_backend_buffer_type_t vx_buffer_type() {
    static ggml_backend_buffer_type buft = {
        /* .iface   = */ {
            /* .get_name         = */ vx_buft_get_name,
            /* .alloc_buffer     = */ vx_buft_alloc_buffer,
            /* .alloc_buffer_n   = */ NULL,
            /* .get_alignment    = */ vx_buft_get_alignment,
            /* .get_max_size     = */ NULL,
            /* .get_alloc_size   = */ NULL,
            /* .get_alloc_size_n = */ NULL,
            /* .is_host          = */ vx_buft_is_host,
        },
        /* .device  = */ vx_reg_get_device(ggml_backend_vortex_reg(), 0),
        /* .context = */ nullptr,
    };
    return &buft;
}

//
// backend
//

struct vx_backend_context {
    // totals over the backend's life, for VXGGML_RESULT
    uint64_t graphs = 0, mul_mats = 0, launches = 0, weights = 0, cycles = 0;
};

static void vx_mul_mat(vx_backend_context * bctx, uint64_t & graph_cycles, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    vx_device_state & s = vx_dev();
    const qgemv_engine e = vx_cfg().engine;
    const ggml_type wtype = src0->type;
    const ggml_type xtype = qgemv_act_type(wtype);
    const uint32_t K = uint32_t(src0->ne[0]);
    const uint32_t M = uint32_t(src0->ne[1]);
    GGML_ASSERT(dst->nb[0] == sizeof(float) && src1->nb[0] == sizeof(float));

    // model weights keep their planes; anything else is uploaded for this op only
    std::unique_ptr<vx_weight_planes> once;
    vx_weight_planes * w = nullptr;
    ggml_backend_buffer_t wbuf = src0->view_src ? src0->view_src->buffer : src0->buffer;
    if (wbuf != nullptr && wbuf->buft == vx_buffer_type() &&
        wbuf->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        auto & slot = ((vx_buffer_context *) wbuf->context)->planes[src0];
        if (!slot) {
            slot = vx_upload_weights(s, src0);
        }
        w = slot.get();
    } else {
        once = vx_upload_weights(s, src0);
        w = once.get();
    }

    vx_kernel_h kernel = vx_kernel(s, qgemv_kernel_name(wtype, e));
    if (e == qgemv_engine::dcmp && s.lut_type != wtype) {
        uint32_t lut[4];
        qgemv_dcmp_lut_words(wtype, lut);
        for (uint32_t i = 0; i < 4; ++i) {
            VX_CHECK(vx_enqueue_dcr_write(s.queue, VX_DCR_DCMP_LUT0 + i, lut[i], 0, nullptr, nullptr));
        }
        s.lut_type = wtype;
    }

    const size_t x_d_bytes = (K / ggml_blck_size(xtype)) * sizeof(float);
    s.x_qs.reserve(s.device, K, VX_MEM_READ);
    s.x_d.reserve(s.device, x_d_bytes, VX_MEM_READ);
    if (xtype == GGML_TYPE_Q8_K) {
        s.x_bsums.reserve(s.device, (K / 16) * sizeof(int16_t), VX_MEM_READ);
    }
    if (e != qgemv_engine::scalar) {
        s.x16.reserve(s.device, K * sizeof(uint16_t), VX_MEM_READ);
    }
    s.y.reserve(s.device, M * sizeof(float), VX_MEM_WRITE);
    s.x_blk.resize(ggml_row_size(xtype, K));
    s.y_host.resize(M);

    kernel_arg_t arg = {};
    arg.w_qs_addr    = w->qs.addr;
    arg.w_d_addr     = w->d.addr;
    arg.w_sc_addr    = w->sc.addr;
    arg.x_qs_addr    = s.x_qs.addr;
    arg.x_d_addr     = s.x_d.addr;
    arg.x_bsums_addr = s.x_bsums.addr;
    arg.x16_addr     = s.x16.addr;
    arg.y_addr       = s.y.addr;
    arg.M            = M;
    arg.K            = K;

    uint32_t grid = 0, block = 0;
    if (e == qgemv_engine::scalar) {
        VX_CHECK(vx_device_max_occupancy_grid(s.device, 1, &M, &grid, &block));
    } else {
        // one warp per tile of rows
        const uint32_t tm = vx_tile_m(s.num_threads);
        grid  = (M + tm - 1) / tm;
        block = s.num_threads;
    }
    vx_launch_info_t li = {};
    li.struct_size  = sizeof(li);
    li.kernel       = kernel;
    li.args_host    = &arg;
    li.args_size    = sizeof(arg);
    li.ndim         = 1;
    li.grid_dim[0]  = grid;
    li.block_dim[0] = block;

    for (int64_t i13 = 0; i13 < src1->ne[3]; ++i13) {
        for (int64_t i12 = 0; i12 < src1->ne[2]; ++i12) {
            for (int64_t i11 = 0; i11 < src1->ne[1]; ++i11) {
                const float * x = (const float *) ((const char *) src1->data + i11 * src1->nb[1] +
                                                   i12 * src1->nb[2] + i13 * src1->nb[3]);
                float * y = (float *) ((char *) dst->data + i11 * dst->nb[1] + i12 * dst->nb[2] +
                                       i13 * dst->nb[3]);

                qgemv_quantize_act(xtype, x, s.x_blk.data(), K);
                qgemv_prepare_acts(wtype, e, s.x_blk.data(), K, s.acts);
                VX_CHECK(vx_enqueue_write(s.queue, s.x_qs.buf, 0, s.acts.qs.data(), K, 0, nullptr, nullptr));
                VX_CHECK(vx_enqueue_write(s.queue, s.x_d.buf, 0, s.acts.d.data(), x_d_bytes, 0, nullptr, nullptr));
                if (!s.acts.bsums.empty()) {
                    VX_CHECK(vx_enqueue_write(s.queue, s.x_bsums.buf, 0, s.acts.bsums.data(),
                                              s.acts.bsums.size() * sizeof(int16_t), 0, nullptr, nullptr));
                }
                if (!s.acts.x16.empty()) {
                    VX_CHECK(vx_enqueue_write(s.queue, s.x16.buf, 0, s.acts.x16.data(),
                                              s.acts.x16.size() * sizeof(uint16_t), 0, nullptr, nullptr));
                }
                VX_CHECK(vx_queue_finish(s.queue, VX_TIMEOUT_INFINITE));

                s.cycles_ok = s.cycles_ok && vx_read_cycles(s, s.cycles0);
                vx_event_h launch_ev = nullptr, read_ev = nullptr;
                VX_CHECK(vx_enqueue_launch(s.queue, &li, 0, nullptr, &launch_ev));
                VX_CHECK(vx_enqueue_read(s.queue, s.y_host.data(), s.y.buf, 0, M * sizeof(float), 1,
                                         &launch_ev, &read_ev));
                VX_CHECK(vx_event_wait_value(read_ev, 1, VX_TIMEOUT_INFINITE));
                vx_event_release(read_ev);
                vx_event_release(launch_ev);
                if (s.cycles_ok && vx_read_cycles(s, s.cycles1)) {
                    uint64_t c = 0;
                    for (uint32_t i = 0; i < s.num_cores; ++i) {
                        c = std::max(c, s.cycles1[i] - s.cycles0[i]);
                    }
                    graph_cycles += c;
                    bctx->cycles += c;
                } else {
                    s.cycles_ok = false;
                }
                memcpy(y, s.y_host.data(), M * sizeof(float));
                bctx->launches++;
                bctx->weights += uint64_t(M) * K;
            }
        }
    }
    bctx->mul_mats++;
}

static const char * vx_backend_get_name(ggml_backend_t backend) {
    return "VORTEX";
    GGML_UNUSED(backend);
}

static void vx_backend_free(ggml_backend_t backend) {
    auto * ctx = (vx_backend_context *) backend->context;
    if (ctx->launches > 0) {
        vx_device_state & s = vx_dev();
        fprintf(stderr,
                "VXGGML_RESULT engine=%s graphs=%" PRIu64 " mul_mats=%" PRIu64 " launches=%" PRIu64
                " weights=%" PRIu64 " cycles=%" PRIu64 "%s\n",
                qgemv_engine_name(vx_cfg().engine), ctx->graphs, ctx->mul_mats, ctx->launches,
                ctx->weights, ctx->cycles, s.cycles_ok ? "" : " (cycle counters unavailable)");
        vx_device_dump_perf(s.device, stderr);
    }
    delete ctx;
    delete backend;
}

static ggml_status vx_backend_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    auto * ctx = (vx_backend_context *) backend->context;
    uint64_t mul_mats = 0, cycles = 0;
    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];
        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        switch (node->op) {
            case GGML_OP_MUL_MAT:
                vx_mul_mat(ctx, cycles, node);
                mul_mats++;
                break;
            case GGML_OP_NONE:
            case GGML_OP_RESHAPE:
            case GGML_OP_VIEW:
            case GGML_OP_PERMUTE:
            case GGML_OP_TRANSPOSE:
                break;
            default:
                GGML_ABORT("%s: unsupported op %s\n", __func__, ggml_op_desc(node));
        }
    }
    if (mul_mats > 0) {
        ctx->graphs++;
        if (getenv("GGML_VORTEX_VERBOSE") != nullptr) {
            fprintf(stderr, "VXGGML_GRAPH mul_mats=%" PRIu64 " cycles=%" PRIu64 "\n", mul_mats, cycles);
        }
    }
    return GGML_STATUS_SUCCESS;
}

static ggml_backend_i vx_backend_i = {
    /* .get_name            = */ vx_backend_get_name,
    /* .free                = */ vx_backend_free,
    /* .set_tensor_async    = */ NULL,
    /* .get_tensor_async    = */ NULL,
    /* .set_tensor_2d_async = */ NULL,
    /* .get_tensor_2d_async = */ NULL,
    /* .cpy_tensor_async    = */ NULL,
    /* .synchronize         = */ NULL,
    /* .graph_plan_create   = */ NULL,
    /* .graph_plan_free     = */ NULL,
    /* .graph_plan_update   = */ NULL,
    /* .graph_plan_compute  = */ NULL,
    /* .graph_compute       = */ vx_backend_graph_compute,
    /* .event_record        = */ NULL,
    /* .event_wait          = */ NULL,
    /* .graph_optimize      = */ NULL,
};

static ggml_guid_t vx_backend_guid() {
    static ggml_guid guid = { 0x5d, 0x0c, 0x7e, 0x93, 0x41, 0xa2, 0x4b, 0x1f,
                              0x9e, 0x36, 0xc8, 0x70, 0x2b, 0xd4, 0x55, 0x18 };
    return &guid;
}

ggml_backend_t ggml_backend_vortex_init(void) {
    if (!vx_cfg().valid) {
        GGML_LOG_ERROR("ggml-vortex: set GGML_VORTEX_KERNEL to qgemv's kernel.vxbin\n");
        return nullptr;
    }
    return new ggml_backend {
        /* .guid    = */ vx_backend_guid(),
        /* .iface   = */ vx_backend_i,
        /* .device  = */ vx_reg_get_device(ggml_backend_vortex_reg(), 0),
        /* .context = */ new vx_backend_context,
    };
}

bool ggml_backend_is_vortex(ggml_backend_t backend) {
    return backend != nullptr && ggml_guid_matches(backend->guid, vx_backend_guid());
}

//
// device
//

static const char * vx_dev_get_name(ggml_backend_dev_t dev) {
    return "VORTEX0";
    GGML_UNUSED(dev);
}

static const char * vx_dev_get_description(ggml_backend_dev_t dev) {
    return "Vortex GPGPU (qgemv kernels)";
    GGML_UNUSED(dev);
}

static void vx_dev_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    // the weights live in host memory; only their planes are on the device
    *free  = 0;
    *total = 0;
    GGML_UNUSED(dev);
}

static enum ggml_backend_dev_type vx_dev_get_type(ggml_backend_dev_t dev) {
    return GGML_BACKEND_DEVICE_TYPE_ACCEL;
    GGML_UNUSED(dev);
}

static void vx_dev_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    props->name        = vx_dev_get_name(dev);
    props->description = vx_dev_get_description(dev);
    props->type        = vx_dev_get_type(dev);
    vx_dev_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {
        /* .async                = */ false,
        /* .host_buffer          = */ false,
        /* .buffer_from_host_ptr = */ false,
        /* .events               = */ false,
        /* .mmap_support         = */ false,
    };
}

static ggml_backend_t vx_dev_init_backend(ggml_backend_dev_t dev, const char * params) {
    return ggml_backend_vortex_init();
    GGML_UNUSED(dev);
    GGML_UNUSED(params);
}

static ggml_backend_buffer_type_t vx_dev_get_buffer_type(ggml_backend_dev_t dev) {
    return vx_buffer_type();
    GGML_UNUSED(dev);
}

static bool vx_dev_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return true;
        case GGML_OP_MUL_MAT: {
            const ggml_tensor * src0 = op->src[0];
            const ggml_tensor * src1 = op->src[1];
            // one 2D weight matrix in ggml's row layout, against f32 activation columns
            return qgemv_kernel_name(src0->type, vx_cfg().engine) != nullptr &&
                   src0->ne[2] == 1 && src0->ne[3] == 1 && ggml_is_contiguous(src0) &&
                   src0->ne[0] <= UINT32_MAX && src0->ne[1] <= UINT32_MAX &&
                   src1->type == GGML_TYPE_F32 && src1->nb[0] == sizeof(float) &&
                   op->type == GGML_TYPE_F32 && op->nb[0] == sizeof(float);
        }
        default:
            return false;
    }
    GGML_UNUSED(dev);
}

// Only this backend's own buffers: a weight left in a CPU buffer (an op this device lacks put it
// there) stays with the CPU instead of being re-uploaded on every token
static bool vx_dev_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    return buft == vx_buffer_type();
    GGML_UNUSED(dev);
}

static const ggml_backend_device_i vx_dev_i = {
    /* .get_name             = */ vx_dev_get_name,
    /* .get_description      = */ vx_dev_get_description,
    /* .get_memory           = */ vx_dev_get_memory,
    /* .get_type             = */ vx_dev_get_type,
    /* .get_props            = */ vx_dev_get_props,
    /* .init_backend         = */ vx_dev_init_backend,
    /* .get_buffer_type      = */ vx_dev_get_buffer_type,
    /* .get_host_buffer_type = */ NULL,
    /* .buffer_from_host_ptr = */ NULL,
    /* .supports_op          = */ vx_dev_supports_op,
    /* .supports_buft        = */ vx_dev_supports_buft,
    /* .offload_op           = */ NULL,
    /* .event_new            = */ NULL,
    /* .event_free           = */ NULL,
    /* .event_synchronize    = */ NULL,
};

//
// registry
//

static const char * vx_reg_get_name(ggml_backend_reg_t reg) {
    return "VORTEX";
    GGML_UNUSED(reg);
}

// no device without a kernel file, so a build with this backend still runs on the CPU alone
static size_t vx_reg_get_device_count(ggml_backend_reg_t reg) {
    return vx_cfg().valid ? 1 : 0;
    GGML_UNUSED(reg);
}

static ggml_backend_dev_t vx_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    GGML_ASSERT(index == 0);
    static ggml_backend_device device = {
        /* .iface   = */ vx_dev_i,
        /* .reg     = */ reg,
        /* .context = */ nullptr,
    };
    return &device;
}

static void * vx_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    return nullptr;
    GGML_UNUSED(reg);
    GGML_UNUSED(name);
}

static const ggml_backend_reg_i vx_reg_i = {
    /* .get_name         = */ vx_reg_get_name,
    /* .get_device_count = */ vx_reg_get_device_count,
    /* .get_device       = */ vx_reg_get_device,
    /* .get_proc_address = */ vx_reg_get_proc_address,
};

ggml_backend_reg_t ggml_backend_vortex_reg(void) {
    static ggml_backend_reg reg = {
        /* .api_version = */ GGML_BACKEND_API_VERSION,
        /* .iface       = */ vx_reg_i,
        /* .context     = */ nullptr,
    };
    return &reg;
}

GGML_BACKEND_DL_IMPL(ggml_backend_vortex_reg)
