# MNFL: NemoChonk-Nano-95B-A7B-Preview on Tesla V100s

**MNFL** (Mistral Nano For Life) is a standalone Linux serving engine for [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (95.2B total, 6.7B active parameters) on Tesla V100-32GB (`sm_70`) GPUs. It loads consolidated safetensors and the Tekken v15 tokenizer directly without GGUF conversion, and serves OpenAI `/v1/chat/completions` and Anthropic `/v1/messages` endpoints with native Multi-Token Prediction (MTP) speculative decoding.

## Architecture

MNFL is written in pure C++17 and eight `.cu` kernel files with zero cuBLAS, cuDNN, CUTLASS, Thrust, or CUB dependencies. All 144 compiled `sm_70` kernels build with zero register spills (`STACK:0 LOCAL:0`) under `-Werror`.

- **Model specialization:** Hard-specialized to NemoChonk-Nano-95B-A7B-Preview's 72-sublayer (40-block) hybrid trunk. It runs 32 Gated Delta Product linear-attention blocks (24 heads, Householder-3) and 8 Sparse `TopK=2048` Multi-Query Attention (MQA) blocks (16 query heads, 1 KV head, 4-head FP8 Indexer). The feed-forward path pairs 28 Latent Shortcut MoE layers (512 MXFP4 routed experts, top-10, plus 1 MXFP8 shared expert) with 4 dense MXFP8 layers, a 3-stream wide residual, and the built-in 1-layer depth-3 MTP head.
- **Decode & CUDA Graphs:** Load-time per-row scale rebasing folds MXFP4, MXFP8, and Q8_0 scales into FP16 before Volta `mma.sync.m8n8k4`, keeping hot decode kernels at or below 64 registers (8 CTAs/SM) with side-stream MoE overlap. Zero-recapture device-driven CUDA Graphs cover concurrency `U = 1..8` (`MTP-3` at `U = 1`, `Joint-2 MTP-3` at `U = 2`, `Joint-3/4 MTP-1` at `U = 3..4`, and graphed target batching at `U = 5..8`).
- **Prefill & mixed read/write pacing:** Prefill uses a 6-rung Volta `m8n8k4` tensor-core GEMM ladder (`8×128` through `128×256` with in-loader MXFP8/Q8_0 unpacking), a 5-tier grouped MXFP4 MoE ladder (`BM = 8..128`), and a 32-query tensor-core FP8 indexer with zero intermediate FP16 weight unpacks. Beside active writers, decoupled Front/Back sub-chunk pacing (`--fnfl-writer-pause-ms`, default `100` ms) keeps writer pauses bounded. Host-RAM checkpoints pin `4,096` and `7,680` token anchors alongside turn-end saves.
- **Host-RAM FP8 KV pool (`--mnfl-kv-host`, standalone `TP2`):** Keeps the 8 trunk + 1 MTP `fp8_ds_mla` (`528 B/row`) sparse KV layers in a single-copy pinned host-RAM buffer (`9.28 GiB` at `4 × 512K`) shared by both GPUs while keeping the compact `132 B/row` FP8 indexer keys in VRAM (`2,376 MiB/card`). A GPU-resident 8-way set-associative LRU hot-row cache (`948 MiB/card`, `204,472` rows/layer, auto-sized leaving `>= 1,024 MiB/card` free) fetches misses with wait-free `uint4` UVA gathers inside the single 40-block CUDA Graph (zero graph splits, zero CPU syncs). Same-step collision spills route through a shared `33 MiB/card` overflow buffer so eviction stays bitwise-exact.
- **Tokenizer & API:** Native Tekken v15 (`262,144`-vocab) tokenizer and Mistral v15 chat/tool protocol supporting reasoning effort (`low`, `high`, `max`, `none`), tool calls, and Anthropic `/v1/messages` compatibility for Claude Code. Prometheus `/metrics` exports `llamacpp:mnfl_kv_cache_{lookups,hits,misses,overflows,miss_bytes}_total` and `llamacpp:mnfl_kv_cache_hit_ratio`.

## Model Files Used

Source repository: [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (Mistral 5 Ecosystem Open-Weight License, `59 GB` total, loaded directly with no GGUF conversion):

| File | Size | Purpose |
| :--- | ---: | :--- |
| `consolidated-00001-of-00004.safetensors` | `19G` | Consolidated model weights (shard 1/4) |
| `consolidated-00002-of-00004.safetensors` | `19G` | Consolidated model weights (shard 2/4) |
| `consolidated-00003-of-00004.safetensors` | `19G` | Consolidated model weights (shard 3/4) |
| `consolidated-00004-of-00004.safetensors` | `3.1G` | Consolidated model weights (shard 4/4) |
| `consolidated.safetensors.index.json` | `5.0M` | Tensor-to-shard index |
| `params.json` | `3.9K` | Model architecture and DSA/MoE metadata |
| `tekken.json` | `32M` | Tekken v15 tokenizer (`262,144` vocab) |
| `LICENSE.md`, `README.md` | `18K` | Model license and card |

## Limitations and Requirements

- **Minimum GPU topology:** Requires at least **2× Tesla V100-32GB (`TP2`)** (`~55.5 GB` total resident weights, `~27.8 GB` per card). Pure VRAM fits up to `4 × 128K` context; adding `--mnfl-kv-host` unlocks **`4 × 512K`** (`2,097,152`-token pool, `9.28 GiB` host RAM, `~1.1 GiB/card` free VRAM) on a single two-card host. Full **`8 × 512K`** or **`4 × 1M`** (`4,194,304`-token pool) on one box exceeds `32 GB` for the in-VRAM FP8 indexer (`4.64 GiB/card`), so `4M` context requires **4× Tesla V100-32GB (`PP2 × TP2`)** across two hosts (or two independent `2TP` servers serving `4 × 512K` each). Single-card (`TP1`) and host-RAM MoE expert caching are not implemented in this release.
- **Text-only:** This release supports text-only chat and tool calling. The Pixtral vision encoder is not yet merged into the release binary.
- **Hardware & OS scope:** Targets NVIDIA Volta (`sm_70`, Tesla V100-32GB) on Linux x86_64 with NVIDIA driver 580 series and CUDA 12.x (12.8 tested; CUDA 13 dropped `sm_70`). Building requires GCC/G++ 14, CMake 3.23+, Ninja, Python 3, and UCX (`pkg-config` `ucx`). The engine loads only `mistralai/NemoChonk-Nano-95B-A7B-Preview` safetensors and is not a general-purpose multi-architecture runtime.
- **RDMA memory locking:** Four-card `PP2 × TP2` over RoCE Verbs RDMA requires `ulimit -l unlimited` (configured via PAM/SSH) and a working UCX/RDMA fabric; UCX falls back to TCP when RDMA is unavailable.
- **Speculative decoding:** Uses the model's built-in MTP head only; external draft models are not supported.

## Benchmarks

All measurements below were recorded on PCIe Tesla V100-32GB cards without NVLink (`NemoChonk-Nano-95B-A7B-Preview`, FP8 KV + FP16 MTP cache).

### 4× Tesla V100-32GB (`PP2 × TP2`, `8 × 512K` Pool over 25G RoCE)

In pure decode with 2-group pipelining (`Group 0` + `Group 1` overlapping Front blocks `0..21` on Node A with Back blocks `22..39`, MTP, and head on Node B):

| Concurrency & Workload | Speculative Mode | Aggregate Throughput | Per-User / Latency |
| :--- | :--- | :--- | :--- |
| `U = 1` solo (`T = 1.0`, short) | `MTP-3` (`W = 4`) | `205.6 tok/s` | `10.9–11.6 ms/round` across depths |
| `U = 1` solo (`9.2K` context) | `MTP-3` (`W = 4`) | `235.7–240.1 tok/s` | `11.51 ms/round` |
| `U = 1` solo (`36.6K` context) | `MTP-3` (`W = 4`) | `257.7–258.0 tok/s` | `11.64 ms/round` |
| `U = 2` concurrent (`1+1`) | Overlapped `MTP-3` | `337–345 tok/s` | `168.7 tok/s` per user |
| `U = 4` concurrent (`2+2`) | Overlapped `Joint-2 MTP-3` | `540–560 tok/s` | `135–140 tok/s` per user |
| `U = 8` concurrent (`4+4`) | Overlapped `Joint-4 MTP-1` | `953.5 tok/s` sum-of-slots (`835.9 tok/s` overlapped window) | `119.2 tok/s` per user |

In prefill and mixed read+write workloads (with `4,096` and `7,680` checkpoint anchors enabled, writer pause target `P = 100 ms`):

| Workload | Reader Throughput | Writer Throughput / Service |
| :--- | :--- | :--- |
| Lone `32K` uncached prefill | `5,378 tok/s` (`6,636 tok/s` @ `pos=0` chunk) | — |
| Paced `32K` reader + `U = 2` writers | `3,541 tok/s` | `67.2 tok/s` agg (`33.6 tok/s` per user) |
| Paced `32K` reader + `U = 4` writers | `3,442 tok/s` | `131.9 tok/s` agg (`113.6 ms` max Front gap) |
| Paced `32K` reader + `U = 7` writers | `3,348 tok/s` | `159.8 tok/s` agg (`22.8 tok/s` per user) |
| Short `37`-token tool append + `4` writers | `22.1 ms` Front service (`0` `over_P`) | `310.7 tok/s` agg (`77.7 tok/s` per user) |

### 2× Tesla V100-32GB (`TP2` Standalone, `4 × 512K` with `--mnfl-kv-host`)

Using `--mnfl-kv-host` (`9.28 GiB` shared pinned host RAM, `948 MiB/card` 8-way LRU VRAM hot-row cache, `~1.09–1.15 GiB/card` free VRAM, uniform `fp8_ds_mla` KV + MTP cache; greedy output bitwise-exact vs pure-VRAM across `64K`, `128K`, and a `64 MiB` continuous-eviction stress test):

| Hardware & Workload | Throughput | Hit Rate / Notes |
| :--- | :--- | :--- |
| PCIe Gen3 `x8` (independent links), `U = 4` @ `128K` | **`365.6 tok/s` agg** (`4.92 ms/slot-rnd`) | `94.50%` hit (`-1.1%` vs pure-VRAM `369.7`) |
| PCIe Gen3 `x8`, `U = 1` solo (`64K` / `128K` / `256K`) | `217.0` / `186.1` / **`157.7 tok/s`** | `100.0%` / `99.95%` / `98.77%` hit |
| PCIe Gen3 `x8`, `32K` cold prefill | `2,763 tok/s` | vs `3,040 tok/s` pure-VRAM |
| PCIe Gen3 `x16` (shared PLX), `U = 4` @ `128K` | **`345.2 tok/s` agg** (`5.21 ms/slot-rnd`) | `94.53%` hit (`389.7` @ `4 × 256K`) |
| PCIe Gen3 `x16`, `U = 1` solo (`64K` / `128K` / `256K`) | `226.3` / `183.5` / **`154.6 tok/s`** | `100.0%` / `99.98%` / `99.08%` hit |
| PCIe Gen3 `x16`, `32K` cold prefill | `3,169 tok/s` | vs `3,634 tok/s` pure-VRAM |
| Live 4-lane agentic coding (`x8` / `x16`) | `90.0` / `95.8 tok/s` med decode | **`97.3%` / `97.6%` hot-KV hit** |

Without `--mnfl-kv-host` (`4 × 128K` purely in VRAM), solo decode reaches **213–236 tok/s**, and four concurrent short-context slots reach **523 tok/s** aggregate.

## Quick Start

### 1. Download the model

```sh
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --local-dir /path/to/models/NemoChonk-Nano-95B-A7B-Preview
```

### 2. Build

```sh
cmake --preset mnfl
ninja -C build-mnfl mnfl-server mnfl-drive mnfl-test
```

The `mnfl` preset configures `gcc-14`, `g++-14`, `/usr/local/cuda-12.8/bin/nvcc`, `CMAKE_CUDA_ARCHITECTURES=70`, and `-DFNFL_WERROR=ON`. Override compiler or CUDA paths with `-D` on the `cmake` line if your toolchain differs.

### 3. Serve on 2× V100-32GB (`TP2` Standalone, `4 × 512K` with `--mnfl-kv-host`)

Pass `--fnfl-split-addr tp2` (or set `MNFL_TP2=1`) so `mnfl-server` runs standalone without connecting to a split follower, and add `--mnfl-kv-host` for `4 × 512K` context (drop `--mnfl-kv-host` and use `-c 524288` for pure-VRAM `4 × 128K`):

```sh
build-mnfl/bin/mnfl-server --host 127.0.0.1 --port 8190 \
  -m /path/to/models/NemoChonk-Nano-95B-A7B-Preview \
  -np 4 -c 2097152 --fnfl-split-addr tp2 --mnfl-kv-host \
  --jinja --metrics --slot-prompt-similarity 0.5 \
  --temp 1.0 --top-p 1.0 --min-p 0.005 --top-k 64 --reasoning-effort max
```

Pass `--mnfl-kv-cache-mb <MB>` to override the auto-sized per-card VRAM hot-row cache (default `-1`, auto-sized leaving `>= 1,024 MiB/card` free).

### 4. Serve on 4× V100-32GB (`PP2 × TP2`, `8 × 512K` over RoCE RDMA)

Both hosts must have `ulimit -l unlimited` in the shell launching the process so UCX can register pinned memory for Verbs RDMA (`ibv_reg_mr`). On `mnfl-drive stage`, `--ctx` specifies **per-slot** context (`524288`), whereas on `mnfl-server`, `-c` specifies the **total pooled** context (`8 × 524288 = 4194304`).

Start the follower on **Node B** (`10.0.0.2` on the RDMA link):

```sh
ulimit -l unlimited
export UCX_TLS=rc_x,self
build-mnfl/bin/mnfl-drive stage \
  --model /path/to/models/NemoChonk-Nano-95B-A7B-Preview \
  --pp-split 22 --listen 0.0.0.0:13471 --slots 8 --ctx 524288
```

Then start the leader on **Node A**:

```sh
ulimit -l unlimited
export UCX_TLS=rc_x,self
build-mnfl/bin/mnfl-server --host 0.0.0.0 --port 8190 \
  -m /path/to/models/NemoChonk-Nano-95B-A7B-Preview \
  -np 8 -c 4194304 --jinja --metrics --slot-prompt-similarity 0.5 \
  --temp 1.0 --top-p 1.0 --min-p 0.005 --top-k 64 --reasoning-effort max \
  --fnfl-split-layer 22 --fnfl-split-addr 10.0.0.2 --fnfl-split-port 13471
```

For `4 × 1M` instead of `8 × 512K`, pass `--slots 4 --ctx 1048576` to `mnfl-drive stage` and `-np 4 -c 4194304` to `mnfl-server`.

### 5. Claude Code Client Setup

MNFL implements the Anthropic `/v1/messages` API alongside OpenAI `/v1/chat/completions`. Point Claude Code at the running server with:

```sh
export ANTHROPIC_BASE_URL=http://127.0.0.1:8190
export ANTHROPIC_AUTH_TOKEN=local
export CLAUDE_CODE_ATTRIBUTION_HEADER=0
export ENABLE_TOOL_SEARCH=false
export CLAUDE_CODE_MAX_CONTEXT_TOKENS=524288
export CLAUDE_CODE_AUTO_COMPACT_WINDOW=384000
```

## CPU Verification

No-GPU unit and loopback wire tests run without touching any CUDA device:

```sh
CUDA_VISIBLE_DEVICES="" build-mnfl/bin/mnfl-test cpu
```

## Credits and License

The HTTP server shell, chat-template helpers, and build scaffolding derive from [llama.cpp and ggml](https://github.com/ggml-org/llama.cpp) under the MIT license ([`LICENSE`](LICENSE)). MNFL shares its V100 serving heritage with [FNFL](https://github.com/bitexploder/fnfl-v100) and [QFFL](https://github.com/bitexploder/qffl-v100). `NemoChonk-Nano-95B-A7B-Preview` is released by Mistral AI under the Mistral 5 Ecosystem Open-Weight License.
