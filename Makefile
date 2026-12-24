P := $(shell brew --prefix llama.cpp)
G := $(shell brew --prefix ggml)
B := build
CFLAGS := -O3 -Wall -mcpu=native -Iinclude -I$(B)
METAL := -fno-objc-arc -framework Metal -framework Foundation -framework Accelerate -framework ImageIO -framework CoreGraphics
# llama.cpp is linked only by the tests that use it as the reference oracle
REF := -I$(P)/include -I$(G)/include -L$(P)/lib -lllama -Wl,-rpath,$(P)/lib -Wno-deprecated-declarations

ENGINE := src/gguf.c src/tokenizer.c src/quant.c src/metalmoe.c src/metal_setup.m src/metalmoe_metal.m src/expert_cache.m src/vision.c src/vit.m
HEADERS := $(wildcard include/*.h) $(B)/kernels_src.h
# Metal source compiled at runtime: the kernel files concatenated, with the shared param structs after common.metal.
# #line keeps compiler errors pointing at the original file.
KERNELS := src/kernels/common.metal include/gpu_params.h src/kernels/matmul.metal src/kernels/norm_hc.metal \
           src/kernels/deltanet.metal src/kernels/attention.metal src/kernels/indexer.metal src/kernels/moe.metal \
           src/kernels/ple.metal src/kernels/mtp.metal src/kernels/inkling2.metal src/kernels/dspark.metal src/kernels/mistral5.metal src/kernels/vit.metal

# engine tests: GPU vs CPU, blocked vs token-by-token, small blocks, long-context decode, sparse vs masked attention
ENGINE_TESTS := gpu_test gpu_bench prefill_test block_test decode_long sparse_cmp split_bench mtp_test spec_test ctx_test recover_test qsa_test sample_test ecache_test snap_test
# tests against llama.cpp
REF_TESTS := tok_test logits_test ref_prefill_test vision_test ink2_logits_test glim_logits_test mi5_logits_test vit_test

all: $(B)/gguf_dump $(B)/metalmoe_image $(B)/expert_stats $(B)/ppl $(B)/metalmoe_server $(B)/metalmoe_agent $(B)/gguf_test $(B)/attn_kernel_test $(B)/quant_test $(B)/ink2_gpu_test $(addprefix $(B)/,$(ENGINE_TESTS) $(REF_TESTS))

$(B)/kernels_src.h: $(KERNELS) | $(B)
	for f in $(KERNELS); do echo "#line 1 \"$$f\""; cat $$f; done | xxd -i -n kernels_metal > $@

$(B)/gguf_dump: tools/gguf_dump.c src/gguf.c include/gguf.h | $(B)
	cc $(CFLAGS) src/gguf.c tools/gguf_dump.c -o $@

# GGUF parser on truncated and corrupted files (no model)
$(B)/gguf_test: tests/gguf_test.c src/gguf.c include/gguf.h | $(B)
	cc $(CFLAGS) src/gguf.c tests/gguf_test.c -o $@

$(B)/tok_test: tests/tok_test.c src/gguf.c src/tokenizer.c $(HEADERS)
	cc $(CFLAGS) src/gguf.c src/tokenizer.c tests/tok_test.c $(REF) -o $@

$(addprefix $(B)/,$(ENGINE_TESTS)): $(B)/%: tests/%.c $(ENGINE) $(HEADERS)
	cc $(CFLAGS) $(ENGINE) $< $(METAL) -o $@

$(B)/expert_stats: tools/expert_stats.c $(ENGINE) $(HEADERS)
	cc $(CFLAGS) $(ENGINE) $< $(METAL) -o $@
$(B)/ppl: tools/ppl.c $(ENGINE) $(HEADERS)
	cc $(CFLAGS) $(ENGINE) $< $(METAL) -o $@

# attention kernels vs a CPU reference on synthetic data (no model)
$(B)/attn_kernel_test: tests/attn_kernel_test.m include/gpu_params.h $(B)/kernels_src.h
	cc $(CFLAGS) $< $(METAL) -o $@

# quantized types: dequant vs ggml, Metal matmuls vs a double reference (no model)
$(B)/quant_test: tests/quant_test.m src/quant.c include/quant.h include/gpu_params.h $(B)/kernels_src.h
	cc $(CFLAGS) src/quant.c $< -I$(G)/include -L$(G)/lib -lggml-base -Wl,-rpath,$(G)/lib $(METAL) -o $@

$(B)/logits_test $(B)/ref_prefill_test: $(B)/%: tests/%.c $(ENGINE) $(HEADERS)
	cc $(CFLAGS) $(ENGINE) $< $(REF) $(METAL) -o $@

# Inkling 2: CPU reference vs llama.cpp (tokens and logits)
INK2 := src/gguf.c src/tokenizer.c src/quant.c src/inkling2.c
# Inkling 2 needs the Qwen4 engine files for the shared pipelines and matmul helpers of its Metal path
INK2_GPU := $(ENGINE) src/inkling2.c src/inkling2_metal.m src/ink2_dspark.c src/glimmer.m src/mistral5.m
$(B)/ink2_logits_test: tests/ink2_logits_test.c $(INK2_GPU) $(HEADERS)
	cc $(CFLAGS) $(INK2_GPU) $< $(REF) $(METAL) -o $@
# Inkling 2 Metal path vs its CPU reference
$(B)/ink2_gpu_test: tests/ink2_gpu_test.c $(INK2_GPU) $(HEADERS)
	cc $(CFLAGS) $(INK2_GPU) $< $(METAL) -o $@
# Muse Glimmer Metal path vs llama.cpp (tokens and logits)
$(B)/glim_logits_test: tests/glim_logits_test.c $(INK2_GPU) $(HEADERS)
	cc $(CFLAGS) $(INK2_GPU) $< $(REF) $(METAL) -o $@
# Mistral 5 Metal path vs llama.cpp (tokens and logits); needs a llama.cpp that knows nemochonk
$(B)/mi5_logits_test: tests/mi5_logits_test.c $(INK2_GPU) $(HEADERS)
	cc $(CFLAGS) $(INK2_GPU) $< $(REF) $(METAL) -o $@
# Anthropic Messages API for Claude Code, Qwen4 or Inkling 2 (metalmoe_server --selftest: no model)
# with macOS's own reader of PDF files and, for the agent, the clipboard
MAC := tools/mac.m -framework AppKit -framework PDFKit
$(B)/metalmoe_server: tools/metalmoe_server.c tools/mac.m tools/mac.h $(INK2_GPU) $(HEADERS)
	cc $(CFLAGS) $(INK2_GPU) $< $(MAC) $(METAL) -o $@ -lcurl

# coding agent in the terminal with the model in the same process (metalmoe_agent --selftest: no model)
AGENT := $(wildcard tools/agent/*.c)
# the engine is linked in: metalmoe_server's request path without its listening socket (METALMOE_EMBED)
$(B)/metalmoe_agent: $(AGENT) tools/agent/agent.h tools/metalmoe_server.c tools/mac.m tools/mac.h $(INK2_GPU) $(HEADERS)
	cc $(CFLAGS) -DMETALMOE_EMBED -Wno-unused-function $(INK2_GPU) tools/metalmoe_server.c $(AGENT) $(MAC) $(METAL) -o $@ -lcurl -lresolv

# pictures with FLUX.2 [klein] (metalmoe_image --selftest: no model)
$(B)/metalmoe_image: tools/metalmoe_image.c src/flux2.m src/gguf.c src/quant.c src/tokenizer.c src/vision.c include/flux2.h $(HEADERS)
	cc $(CFLAGS) src/flux2.m src/gguf.c src/quant.c src/tokenizer.c src/vision.c $< $(METAL) -framework MetalPerformanceShadersGraph -framework MetalPerformanceShaders -o $@

# image input vs llama.cpp mtmd: embeddings and logits
$(B)/vision_test: tests/vision_test.c $(ENGINE) $(HEADERS)
	cc $(CFLAGS) $(ENGINE) $< $(REF) -lmtmd $(METAL) -o $@
$(B)/vit_test: tests/vit_test.c $(INK2_GPU) $(HEADERS)
	cc $(CFLAGS) $(INK2_GPU) $< $(REF) -lmtmd $(METAL) -o $@

$(B):
	mkdir -p $@

# regenerate the pre-tokenizer's Unicode tables (committed: they depend on the Python version's Unicode data)
unicode:
	python3 tools/gen_unicode.py > include/unicode_tab.h

clean:
	rm -rf $(B)

# the tests that need no model, in a few seconds; the agent's with a home of its own
check: $(addprefix $(B)/,metalmoe_server metalmoe_agent metalmoe_image gguf_test quant_test sample_test attn_kernel_test)
	$(B)/metalmoe_server --selftest
	mkdir -p $(B)/home && HOME=$(CURDIR)/$(B)/home $(B)/metalmoe_agent --selftest
	$(B)/metalmoe_image --selftest
	$(B)/gguf_test
	$(B)/quant_test
	$(B)/sample_test
	$(B)/attn_kernel_test

# the Mac app: one window for the engine, the models, the agent and their settings (app/). It runs the programs of build/
APP := $(B)/MetalMoE.app/Contents
app: $(APP)/MacOS/MetalMoE $(B)/metalmoe_server $(B)/metalmoe_agent $(B)/metalmoe_image $(B)/gguf_dump
$(APP)/MacOS/MetalMoE: $(wildcard app/*.swift) app/Info.plist tools/icon.swift | $(B)
	mkdir -p $(APP)/MacOS $(APP)/Resources
	swift tools/icon.swift $(B)/AppIcon.iconset && iconutil -c icns $(B)/AppIcon.iconset -o $(APP)/Resources/AppIcon.icns
	swiftc -O -parse-as-library -swift-version 6 -default-isolation MainActor -target arm64-apple-macos26.0 app/*.swift -o $@
	cp app/Info.plist $(APP)/Info.plist
	plutil -replace MetalMoERepo -string "$(CURDIR)" $(APP)/Info.plist
	codesign --force --sign - $(B)/MetalMoE.app
check-app: app
	mkdir -p $(B)/home && HOME=$(CURDIR)/$(B)/home $(APP)/MacOS/MetalMoE --selftest

.PHONY: all check unicode clean app check-app

# DSpark drafter against the target's greedy decoding: CPU reference, or (gpu) speculative decoding on the GPU
$(B)/ink2_dspark_test: tests/ink2_dspark_test.c $(INK2_GPU) $(HEADERS)
	cc $(CFLAGS) $(INK2_GPU) $< $(METAL) -o $@
