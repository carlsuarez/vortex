// Would the tcu and dcmp engines' fp16 arithmetic change llama.cpp's greedy tokens?
//
// It runs a model twice: on ggml's CPU path (the reference), and with every quantized
// MUL_MAT's result replaced by the exact value the engines compute (tcu_emul.h, proven against
// the simulators by emul_check), through llama.cpp's eval callback. No Vortex backend or device
// is involved, so the result covers the engines' arithmetic, not a backend's plumbing.
//
//   token_match -m model.gguf [-n 16] [-p "prompt"]
//
// Besides the greedy comparison, a teacher-forced pass feeds the engine run the reference's own
// tokens and reports, per position, whether the argmax agrees, how far apart the reference's
// two best logits are and how far the engine's logits move.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include "tcu_emul.h"
#include <ggml-backend.h>
#include <llama.h>

struct stats_t {
  uint64_t nodes = 0;
  uint64_t rows = 0;
  std::string skipped; // quantized MUL_MATs with a type the emulation lacks
};
static stats_t g_stats;

static bool emulated(const ggml_tensor* t) {
  if (t->op != GGML_OP_MUL_MAT)
    return false;
  const ggml_tensor* w = t->src[0];
  const ggml_tensor* x = t->src[1];
  if (!ggml_is_quantized(w->type) || x->type != GGML_TYPE_F32)
    return false;
  if (w->ne[2] != 1 || w->ne[3] != 1 || !ggml_is_contiguous(w) || !ggml_is_contiguous(x))
    return false;
  switch (w->type) {
  case GGML_TYPE_Q8_0:
  case GGML_TYPE_Q4_0:
  case GGML_TYPE_IQ4_NL:
  case GGML_TYPE_MXFP4:
    return true;
  default:
    return false;
  }
}

// y = W x for each column of x, as the engines compute it; results overwrite t
static void override_node(ggml_tensor* t) {
  const ggml_tensor* w = t->src[0];
  const ggml_tensor* x = t->src[1];
  GGML_ASSERT(ggml_backend_buffer_is_host(w->buffer) && ggml_backend_buffer_is_host(t->buffer));
  const int64_t K = w->ne[0], M = w->ne[1];
  std::vector<uint8_t> x_blk(ggml_row_size(GGML_TYPE_Q8_0, K));
  std::vector<float> x_deq(K), y(M);
  std::vector<uint16_t> x16;
  for (int64_t col = 0; col < ggml_nelements(t) / M; ++col) {
    const float* xs = reinterpret_cast<const float*>(static_cast<const char*>(x->data) + col * x->nb[1]);
    ggml_get_type_traits(GGML_TYPE_Q8_0)->from_float_ref(xs, x_blk.data(), K);
    ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(x_blk.data(), x_deq.data(), K);
    tcu_emul::make_x16(w->type, x_deq, x16);
    tcu_emul::gemv(w->type, w->data, M, K, x16, y.data());
    memcpy(static_cast<char*>(t->data) + col * t->nb[1], y.data(), M * sizeof(float));
    g_stats.rows += M;
  }
  ++g_stats.nodes;
}

static bool cb_eval(ggml_tensor* t, bool ask, void* /*user*/) {
  if (!ask) {
    if (emulated(t))
      override_node(t);
    return true;
  }
  if (t->op == GGML_OP_MUL_MAT && ggml_is_quantized(t->src[0]->type) && !emulated(t) && t->src[1]->type == GGML_TYPE_F32)
    g_stats.skipped = ggml_type_name(t->src[0]->type);
  return emulated(t);
}

static void set_tokens(llama_batch_ext* batch, const llama_token* toks, int32_t n, llama_pos pos0) {
  llama_batch_ext_clear(batch);
  for (int32_t i = 0; i < n; ++i) {
    const int32_t idx = llama_batch_ext_add_token(batch, 0, toks[i]);
    const llama_pos pos = pos0 + i;
    llama_batch_ext_set_pos(batch, idx, &pos);
  }
  llama_batch_ext_set_output_logits(batch, n - 1, true);
}

struct step_t {
  llama_token token = -1;
  float top1 = 0, gap = 0;        // the best logit and its lead over the second
  std::vector<float> logits;
};

struct run_t {
  std::vector<step_t> steps;
  std::vector<llama_token> tokens;
};

// Feeds prompt, then n - 1 further tokens: greedy when forced is null, else the given tokens.
// Step i holds the logits that chose token i of the continuation.
static run_t generate(llama_model* model, const std::vector<llama_token>& prompt, int n, bool override_on,
                      const std::vector<llama_token>* forced, bool keep_logits) {
  llama_context_params cp = llama_context_default_params();
  cp.n_ctx = int(prompt.size()) + n + 1;
  cp.n_batch = int(prompt.size());
  cp.n_threads = 0;
  if (override_on)
    cp.cb_eval = cb_eval;
  llama_context* ctx = llama_init_from_model(model, cp);
  GGML_ASSERT(ctx != nullptr);
  const llama_vocab* vocab = llama_model_get_vocab(model);
  const int n_vocab = llama_vocab_n_tokens(vocab);

  run_t r;
  llama_batch_ext* batch = llama_batch_ext_init(ctx);
  set_tokens(batch, prompt.data(), int(prompt.size()), 0);
  for (int pos = int(prompt.size()), i = 0; i < n; ++i) {
    GGML_ASSERT(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0);
    const float* lg = llama_get_logits_ith(ctx, -1);
    step_t s;
    int best = 0, second = -1;
    for (int v = 1; v < n_vocab; ++v) {
      if (lg[v] > lg[best]) {
        second = best;
        best = v;
      } else if (second < 0 || lg[v] > lg[second]) {
        second = v;
      }
    }
    s.token = best;
    s.top1 = lg[best];
    s.gap = lg[best] - lg[second];
    if (keep_logits)
      s.logits.assign(lg, lg + n_vocab);
    r.steps.push_back(s);
    r.tokens.push_back(best);
    const llama_token next = forced ? (*forced)[i] : best;
    if (!forced && llama_vocab_is_eog(vocab, next))
      break;
    set_tokens(batch, &next, 1, pos++);
  }
  llama_batch_ext_free(batch);
  llama_free(ctx);
  return r;
}

static std::string piece(const llama_vocab* vocab, llama_token t) {
  char buf[128];
  const int n = llama_token_to_piece(vocab, t, buf, sizeof(buf), 0, true);
  return n < 0 ? std::string("?") : std::string(buf, n);
}

int main(int argc, char** argv) {
  std::string path, prompt = "Once upon a time";
  int n = 16;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "-m" && i + 1 < argc) path = argv[++i];
    else if (a == "-n" && i + 1 < argc) n = atoi(argv[++i]);
    else if (a == "-p" && i + 1 < argc) prompt = argv[++i];
  }
  if (path.empty()) {
    fprintf(stderr, "usage: token_match -m model.gguf [-n 16] [-p prompt]\n");
    return 2;
  }

  llama_backend_init();
  llama_log_set([](ggml_log_level, const char*, void*) {}, nullptr);
  llama_model_params mp = llama_model_default_params();
  // weights in ggml's own block layout, as the engines read them (no repacked buffers)
  mp.use_extra_bufts = false;
  mp.n_gpu_layers = 0;
  llama_model* model = llama_model_load_from_file(path.c_str(), mp);
  GGML_ASSERT(model != nullptr);
  const llama_vocab* vocab = llama_model_get_vocab(model);

  std::vector<llama_token> toks(prompt.size() + 8);
  const int n_prompt = llama_tokenize(vocab, prompt.c_str(), int(prompt.size()), toks.data(), int(toks.size()), true, true);
  GGML_ASSERT(n_prompt > 0);
  toks.resize(n_prompt);

  const run_t ref = generate(model, toks, n, false, nullptr, true);
  g_stats = stats_t();
  const run_t eng = generate(model, toks, n, true, nullptr, false);
  const stats_t greedy_stats = g_stats;
  const run_t forced = generate(model, toks, int(ref.tokens.size()), true, &ref.tokens, true);

  printf("model %s\nprompt tokens %d, predicted %zu (cpu) / %zu (engine)\n", path.c_str(), n_prompt,
         ref.tokens.size(), eng.tokens.size());
  if (!greedy_stats.skipped.empty())
    printf("note: MUL_MATs of type %s are not emulated and ran on the CPU\n", greedy_stats.skipped.c_str());
  std::string ct, et;
  for (auto t : ref.tokens) ct += piece(vocab, t);
  for (auto t : eng.tokens) et += piece(vocab, t);
  printf("cpu    : %s\nengine : %s\n", ct.c_str(), et.c_str());

  size_t first = ref.tokens.size();
  for (size_t i = 0; i < ref.tokens.size() && i < eng.tokens.size(); ++i)
    if (ref.tokens[i] != eng.tokens[i]) {
      first = i;
      break;
    }
  const bool greedy_match = (first == ref.tokens.size()) && ref.tokens.size() == eng.tokens.size();

  // teacher-forced: same prefix at every position
  int argmax_diff = 0;
  float min_gap = 1e30f, max_dlogit = 0;
  for (size_t i = 0; i < ref.steps.size(); ++i) {
    float d = 0;
    for (size_t v = 0; v < ref.steps[i].logits.size(); ++v)
      d = std::max(d, std::fabs(ref.steps[i].logits[v] - forced.steps[i].logits[v]));
    max_dlogit = std::max(max_dlogit, d);
    min_gap = std::min(min_gap, ref.steps[i].gap);
    const bool same = ref.steps[i].token == forced.steps[i].token;
    if (!same) ++argmax_diff;
    printf("  step %2zu  cpu=%-14s engine=%-14s top-2 gap %8.4f  max |dlogit| %8.5f  %s\n", i,
           piece(vocab, ref.steps[i].token).c_str(), piece(vocab, forced.steps[i].token).c_str(),
           ref.steps[i].gap, d, same ? "" : "<- argmax differs");
  }
  printf("TOKENS_RESULT model=%s nodes=%llu rows=%llu greedy_match=%d first_mismatch=%d predicted=%zu "
         "forced_argmax_diffs=%d min_top2_gap=%.4f max_dlogit=%.5f\n",
         path.substr(path.find_last_of('/') + 1).c_str(), (unsigned long long)greedy_stats.nodes,
         (unsigned long long)greedy_stats.rows, greedy_match ? 1 : 0, greedy_match ? -1 : int(first),
         ref.tokens.size(), argmax_diff, min_gap, max_dlogit);
  llama_model_free(model);
  return 0;
}
