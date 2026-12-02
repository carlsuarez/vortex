# Host tools for the token-match check. They link llama.cpp's CPU build, so build and run them
# in the container (docker/vx) from this directory:
#   docker/vx bash -c 'cd tests/regression/qgemv/tokens && make'       # binaries in build/qgemv_tokens
VORTEX_HOME ?= $(abspath ../../../..)
LLAMA_DIR   ?= $(VORTEX_HOME)/../llama.cpp
OUT         ?= $(VORTEX_HOME)/build/qgemv_tokens
CXXFLAGS    ?= -std=c++17 -O2 -Wall -Wextra
CPPFLAGS    += -I$(VORTEX_HOME)/sw/common -isystem $(LLAMA_DIR)/ggml/include -isystem $(LLAMA_DIR)/include
LDFLAGS     += -L$(LLAMA_DIR)/build-cpu/bin -Wl,-rpath,$(LLAMA_DIR)/build-cpu/bin -pthread
GGML        := -lggml-base -lggml -lggml-cpu
DEPS        := tcu_emul.h ../blocks.h $(VORTEX_HOME)/sw/common/fedp.h

all: $(OUT)/emul_check $(OUT)/token_match

$(OUT)/emul_check: emul_check.cpp $(DEPS) | $(OUT)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $< -o $@ $(LDFLAGS) $(GGML)

$(OUT)/token_match: token_match.cpp $(DEPS) | $(OUT)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $< -o $@ $(LDFLAGS) -lllama $(GGML)

$(OUT):
	mkdir -p $@

clean:
	rm -f $(OUT)/emul_check $(OUT)/token_match

.PHONY: all clean
