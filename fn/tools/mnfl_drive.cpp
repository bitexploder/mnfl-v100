// MNFL driver binary (pure C++17, zero CUDA headers).
// Commands:
// version
// inspect [--model DIR] [--pp-split N] [--q6k-head] [--fp16-gdp]
// load-back [--model DIR] [--pp-split N] [--q6k-head] [--fp16-gdp]
// stage [--model DIR] [--pp-split 22] [--listen 0.0.0.0:13371] [--slots 4] [--ctx 32768]
// [--q6k-head] [--fp16-gdp] [--fp16-kv] [--dev0 0] [--dev1 1]
// generate [--model DIR] [--pp-split 22] [--addr 10.0.0.2] [--port 13371] [--slots 1] [--ctx 8192]
// [--tokens 1,1234,5678] [--n-gen 16] [--temp 0.0]

#include "fn/fnfl.h"
#include "fn/mnfl/config.h"
#include "fn/mnfl/loader/manifest.h"
#include "fn/mnfl/loader/quant_gpu.h"
#include "fn/mnfl/loader/weights.h"
#include "fn/mnfl/runtime/pp_link.h"
#include "fn/mnfl/runtime/stage_runner.h"
#include "fn/mnfl/vocab/tekken.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace fn::mnfl;
using namespace fn::mnfl::runtime;

namespace {

std::vector<int32_t> parse_csv_ids(const std::string & s) {
    std::vector<int32_t> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(std::atoi(item.c_str()));
    }
    return out;
}

void parse_host_port(const std::string & hp, std::string & host, uint16_t & port) {
    const size_t colon = hp.rfind(':');
    if (colon != std::string::npos) {
        host = hp.substr(0, colon);
        port = static_cast<uint16_t>(std::atoi(hp.substr(colon + 1).c_str()));
    } else {
        host = hp;
    }
}

} // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: mnfl-drive [--version | inspect | load-back | stage | generate | test-1m-back | bench-stage] [options]\n");
        return 2;
    }

    const std::string cmd = argv[1];
    if (cmd == "--version" || cmd == "-v") {
        std::printf("mnfl-drive %s (%s)\n", fnfl_build_commit(), fnfl_engine_name());
        return 0;
    }

    std::string model_dir = default_model_dir;
    std::string addr      = "0.0.0.0";
    uint16_t    port      = 13371;
    int32_t     pp_split  = default_pp_split;
    int32_t     dev0      = 0;
    int32_t     dev1      = 1;
    int32_t     n_slots   = 1;
    int32_t     ctx_slot  = 32768;
    int32_t     n_gen     = 16;
    float       temp      = 0.0f;
    const char * q6k_env = std::getenv("MNFL_Q6K_HEAD");
    bool         q6k_head  = (q6k_env != nullptr && std::string(q6k_env) == "1");
    bool        fp16_gdp  = false;
    bool        fp8_kv    = true;
    bool        tp2_mode  = false;
    bool        no_graphs = false;
    int32_t     mtp_depth = -1;
    std::string role_str  = "front";
    int32_t     bench_iters = 40;
    std::string tok_csv   = "1,1234,5678";
    std::string prompt_text;
    std::string prompt_file;
    std::string suite_file;

    if (cmd == "generate") addr = "10.0.0.2";

    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) {
            model_dir = argv[++i];
        } else if (a == "--pp-split" && i + 1 < argc) {
            pp_split = std::atoi(argv[++i]);
        } else if (a == "--listen" && i + 1 < argc) {
            parse_host_port(argv[++i], addr, port);
        } else if (a == "--addr" && i + 1 < argc) {
            addr = argv[++i];
        } else if (a == "--port" && i + 1 < argc) {
            port = static_cast<uint16_t>(std::atoi(argv[++i]));
        } else if (a == "--slots" && i + 1 < argc) {
            n_slots = std::atoi(argv[++i]);
        } else if (a == "--ctx" && i + 1 < argc) {
            ctx_slot = std::atoi(argv[++i]);
        } else if (a == "--tokens" && i + 1 < argc) {
            tok_csv = argv[++i];
        } else if (a == "--prompt" && i + 1 < argc) {
            prompt_text = argv[++i];
        } else if (a == "--prompt-file" && i + 1 < argc) {
            prompt_file = argv[++i];
        } else if (a == "--suite-file" && i + 1 < argc) {
            suite_file = argv[++i];
        } else if (a == "--n-gen" && i + 1 < argc) {
            n_gen = std::atoi(argv[++i]);
        } else if (a == "--temp" && i + 1 < argc) {
            temp = static_cast<float>(std::atof(argv[++i]));
        } else if (a == "--dev0" && i + 1 < argc) {
            dev0 = std::atoi(argv[++i]);
        } else if (a == "--dev1" && i + 1 < argc) {
            dev1 = std::atoi(argv[++i]);
        } else if (a == "--q6k-head") {
            q6k_head = true;
        } else if (a == "--fp16-gdp") {
            fp16_gdp = true;
        } else if (a == "--fp16-kv") {
            fp8_kv = false;
        } else if (a == "--tp2") {
            tp2_mode = true;
        } else if (a == "--no-graphs") {
            no_graphs = true;
        } else if (a == "--mtp" && i + 1 < argc) {
            mtp_depth = std::atoi(argv[++i]);
        } else if (a == "--role" && i + 1 < argc) {
            role_str = argv[++i];
        } else if (a == "--iters" && i + 1 < argc) {
            bench_iters = std::atoi(argv[++i]);
        } else {
            std::fprintf(stderr, "unknown option: %s\n", a.c_str());
            return 2;
        }
    }

    if (cmd == "inspect") {
        checkpoint_manifest m;
        std::string err;
        if (!load_manifest(model_dir, m, err)) {
            std::fprintf(stderr, "error: %s\n", err.c_str());
            return 1;
        }
        auto gib = [](uint64_t b) { return static_cast<double>(b) / (1024.0 * 1024.0 * 1024.0); };
        const auto fb = compute_stage_vram_budget(false, pp_split, q6k_head, fp16_gdp);
        const auto bb = compute_stage_vram_budget(true, pp_split, q6k_head, fp16_gdp);
        const auto sb = compute_standalone_vram_budget(q6k_head, fp16_gdp);
        std::printf("model=%s shards=%zu total_tensors=%d vision_skipped=%d text_mapped=%d mxfp8=%d\n",
                    model_name, m.shards.size(), m.stats.total_tensors, m.stats.vision_skipped,
                    m.stats.text_mapped, m.stats.mxfp8_pairs);
        std::printf("pp_split=%d front_per_card=%.3f GiB back_per_card=%.3f GiB standalone_tp2=%.3f GiB (q6k_head=%d fp16_gdp=%d)\n",
                    pp_split, gib(fb.total_bytes()), gib(bb.total_bytes()), gib(sb.total_bytes()),
                    q6k_head ? 1 : 0, fp16_gdp ? 1 : 0);
        return 0;
    }

    if (cmd == "load-back") {
        checkpoint_manifest m;
        std::string err;
        if (!load_manifest(model_dir, m, err)) {
            std::fprintf(stderr, "manifest error: %s\n", err.c_str());
            return 1;
        }
        load_options opts{};
        opts.role     = stage_role::back;
        opts.pp_split = pp_split;
        opts.dev0     = dev0;
        opts.dev1     = dev1;
        opts.q6k_head = q6k_head;
        opts.fp16_gdp = fp16_gdp;
        box_weights bw;
        if (!load_box_weights(m, opts, bw, err)) {
            std::fprintf(stderr, "load error: %s\n", err.c_str());
            return 1;
        }
        auto gib = [](uint64_t b) { return static_cast<double>(b) / (1024.0 * 1024.0 * 1024.0); };
        std::printf("loaded back stage blocks [%d..%d) + MTP in %.1f ms (card%d=%.3f GiB, card%d=%.3f GiB)\n",
                    bw.block_begin, bw.block_end, bw.load_ms,
                    dev0, gib(bw.cards[0].arena_bytes), dev1, gib(bw.cards[1].arena_bytes));
        bw.release();
        return 0;
    }

    if (cmd == "stage") {
        checkpoint_manifest m;
        std::string err;
        if (!load_manifest(model_dir, m, err)) {
            std::fprintf(stderr, "manifest error: %s\n", err.c_str());
            return 1;
        }
        const char * g_env = std::getenv("MNFL_GRAPHS");
        stage_config scfg{};
        scfg.role       = stage_role::back;
        scfg.pp_split   = pp_split;
        scfg.dev0       = dev0;
        scfg.dev1       = dev1;
        scfg.n_slots    = n_slots;
        scfg.ctx_slot   = ctx_slot;
        scfg.q6k_head   = q6k_head;
        scfg.fp16_gdp   = fp16_gdp;
        scfg.fp8_kv     = fp8_kv;
        scfg.use_graphs = !no_graphs && (g_env == nullptr || std::string(g_env) != "0");

        stage_runner back;
        if (!back.init(m, scfg, err)) {
            std::fprintf(stderr, "stage init error: %s\n", err.c_str());
            return 1;
        }
        if (!pp_follower_serve(back, addr, port, err)) {
            std::fprintf(stderr, "stage serve error: %s\n", err.c_str());
            back.release();
            return 1;
        }
        back.release();
        return 0;
    }

    if (cmd == "test-1m-back") {
        // Part 3: Real Node B Back-stage allocation at 4x1M / 8x512K + >2 GiB offset KV/indexer/attention check.
        checkpoint_manifest m;
        std::string err;
        if (!load_manifest(model_dir, m, err)) {
            std::fprintf(stderr, "manifest error: %s\n", err.c_str());
            return 1;
        }
        stage_config scfg{};
        scfg.role       = stage_role::back;
        scfg.pp_split   = pp_split;
        scfg.dev0       = dev0;
        scfg.dev1       = dev1;
        scfg.n_slots    = n_slots;
        scfg.ctx_slot   = ctx_slot;
        scfg.q6k_head   = q6k_head;
        scfg.fp16_gdp   = fp16_gdp;
        scfg.fp8_kv     = fp8_kv;
        scfg.use_graphs = false;

        stage_runner back;
        if (!back.init(m, scfg, err)) {
            std::fprintf(stderr, "test-1m-back init error: %s\n", err.c_str());
            return 1;
        }
        auto mib = [](uint64_t b) { return static_cast<double>(b) / (1024.0 * 1024.0); };
        gpu_mem_stats ms0{}, ms1{};
        if (!gpu_mem_info(dev0, ms0, err) || !gpu_mem_info(dev1, ms1, err)) {
            std::fprintf(stderr, "gpu_mem_info error: %s\n", err.c_str());
            back.release();
            return 1;
        }
        const int32_t hi_slot = n_slots - 1;
        const int32_t hi_pos  = ctx_slot - 6; // e.g. seq=3, pos=1,048,570 -> > 3.22 GiB byte offset in FP16 mtp_cache!
        const int64_t kv_off_bytes =
            (static_cast<int64_t>(hi_slot) * ctx_slot + hi_pos) * 1024LL;
        std::printf("1M-back init PASS: slots=%d ctx=%d | GPU%d used=%.1f MiB free=%.1f MiB | GPU%d used=%.1f MiB free=%.1f MiB | test(seq=%d, pos=%d, mtp_kv_off=%.3f GiB)\n",
                    n_slots, ctx_slot,
                    dev0, mib(ms0.total_bytes - ms0.free_bytes), mib(ms0.free_bytes),
                    dev1, mib(ms1.total_bytes - ms1.free_bytes), mib(ms1.free_bytes),
                    hi_slot, hi_pos, static_cast<double>(kv_off_bytes) / (1024.0 * 1024.0 * 1024.0));

        // Write + attend at hi_slot, hi_pos through real Back blocks 22..39 (FP8 MQA) AND FP16 mtp_cache (>3.22 GiB)!
        std::vector<float> bnd(static_cast<size_t>(4) * wide_dim, 0.01f);
        for (size_t i = 0; i < bnd.size(); ++i) {
            bnd[i] = 0.02f * std::sin(static_cast<float>(i % 257) * 0.1f);
        }
        const int32_t  toks[4] = {1, 1000, 2000, 3000};
        sample_params  sp{};
        sp.temperature = 0.0f;
        back_step_out  out{};
        // 1. Run 4-token prefill chunk at hi_pos (populates both target FP8 MQA caches & FP16 mtp_cache > 3.22 GiB!)
        if (!back.run_back(hi_slot, hi_pos, 4, bnd.data(), boundary_fmt::f32, /*want_logits=*/true,
                           sp, static_cast<int64_t>(hi_pos + 4), out, err,
                           toks, /*mtp_prefill_cache=*/true, /*next_chunk_first_tok=*/-1, false)) {
            std::fprintf(stderr, "test-1m-back run_back error: %s\n", err.c_str());
            back.release();
            return 1;
        }
        // 2. Run MTP draft at hi_pos + 3 (writes & attends FP16 mtp_cache at > 3.22 GiB offset!)
        int32_t     dtoks[3]  = {};
        sample_dist ddists[3] = {};
        if (!back.run_standalone_mtp_draft(hi_slot, hi_pos + 3, &out.token, 1, 3,
                                           sp, static_cast<int64_t>(hi_pos + 5), dtoks, ddists, err)) {
            std::fprintf(stderr, "test-1m-back mtp_draft error: %s\n", err.c_str());
            back.release();
            return 1;
        }
        // 3. Run Back verify at hi_pos + 4 (attends target FP8 MQA at > 2.2 GiB offset!)
        const int32_t v_pos = hi_pos + 4;
        const int32_t rgdp  = 0;
        const int32_t wgdp[1][4] = {{1, 2, 3, 0}};
        back_step_out vouts[2]{};
        if (!back.run_back_verify(1, 2, &hi_slot, &v_pos, &rgdp, wgdp, bnd.data(), &sp, true, vouts, err)) {
            std::fprintf(stderr, "test-1m-back run_back_verify error: %s\n", err.c_str());
            back.release();
            return 1;
        }
        const int32_t nonf = out.nonfinite + vouts[0].nonfinite + vouts[1].nonfinite;
        const bool    ok_fin = std::isfinite(out.best_logit) && std::isfinite(vouts[0].best_logit) &&
                               std::isfinite(vouts[1].best_logit) && nonf == 0;
        std::printf("1M-back >2GiB kernel check %s: tok0=%d best_logit=%.4f drafts=[%d,%d,%d] verify_logits=(%.4f, %.4f) nonfinite=%d\n",
                    ok_fin ? "PASS" : "FAIL", out.token, out.best_logit, dtoks[0], dtoks[1], dtoks[2],
                    vouts[0].best_logit, vouts[1].best_logit, nonf);
        back.release();
        return ok_fin ? 0 : 1;
    }

    if (cmd == "bench-stage") {
        // Section 4: Isolated Front (blocks 0..21) or Back (blocks 22..39 + head + MTP) graphed ms/round timing!
        checkpoint_manifest m;
        std::string err;
        if (!load_manifest(model_dir, m, err)) {
            std::fprintf(stderr, "manifest error: %s\n", err.c_str());
            return 1;
        }
        const bool is_front = (role_str == "front");
        stage_config scfg{};
        scfg.role       = is_front ? stage_role::front : stage_role::back;
        scfg.pp_split   = pp_split;
        scfg.dev0       = dev0;
        scfg.dev1       = dev1;
        scfg.n_slots    = std::max<int32_t>(4, n_slots);
        scfg.ctx_slot   = std::max<int32_t>(2048, ctx_slot);
        scfg.q6k_head   = q6k_head;
        scfg.fp16_gdp   = fp16_gdp;
        scfg.fp8_kv     = fp8_kv;
        scfg.use_graphs = !no_graphs;

        stage_runner runner;
        if (!runner.init(m, scfg, err)) {
            std::fprintf(stderr, "bench-stage init error: %s\n", err.c_str());
            return 1;
        }
        void * host_bnd = nullptr;
        const size_t bcap = boundary_payload_bytes(8, boundary_fmt::f32);
        if (!gpu_malloc_host(bcap, &host_bnd, err)) {
            std::fprintf(stderr, "gpu_malloc_host error: %s\n", err.c_str());
            runner.release();
            return 1;
        }
        std::memset(host_bnd, 0, bcap);
        for (size_t i = 0; i < bcap / sizeof(float); ++i) {
            static_cast<float *>(host_bnd)[i] = 0.01f * std::sin(static_cast<float>(i % 127));
        }

        const int32_t slots4[4]    = {0, 1, 2, 3};
        const int32_t rgdp4[4]     = {0, 0, 0, 0};
        const int32_t wgdp4[4][4]  = {{1, 2, 3, 0}, {1, 2, 3, 0}, {1, 2, 3, 0}, {1, 2, 3, 0}};
        const int32_t flat8[8]     = {1, 100, 200, 300, 400, 500, 600, 700};
        sample_params samps4[4]{};
        for (int i = 0; i < 4; ++i) { samps4[i].temperature = 0.0f; samps4[i].top_k = 64; }

        if (is_front) {
            struct fcase { const char * name; int32_t U; int32_t W; };
            const fcase fcases[] = {
                {"Front U=1 W=4 (T=4, MTP-3)",       1, 4},
                {"Front U=2 W=4 (T=8, Joint-2 MTP3)", 2, 4},
                {"Front U=4 W=2 (T=8, Joint-4 MTP1)", 4, 2},
            };
            for (const auto & fc : fcases) {
                int32_t pos[4] = {64, 64, 64, 64};
                // Warmup + capture (calls 0 and 1 capture; call 2..4 verify 0 recaptures)
                for (int w = 0; w < 5; ++w) {
                    if (!runner.run_front_verify(fc.U, fc.W, slots4, pos, flat8, rgdp4, wgdp4, host_bnd, err)) {
                        std::fprintf(stderr, "front warmup error: %s\n", err.c_str());
                        gpu_free_host(host_bnd);
                        runner.release();
                        return 1;
                    }
                    for (int u = 0; u < fc.U; ++u) pos[u] += fc.W;
                }
                const int32_t caps_before = runner.graph_capture_count();
                const auto t0 = std::chrono::steady_clock::now();
                for (int it = 0; it < bench_iters; ++it) {
                    if (!runner.run_front_verify(fc.U, fc.W, slots4, pos, flat8, rgdp4, wgdp4, host_bnd, err)) {
                        std::fprintf(stderr, "front bench error: %s\n", err.c_str());
                        gpu_free_host(host_bnd);
                        runner.release();
                        return 1;
                    }
                    for (int u = 0; u < fc.U; ++u) pos[u] += fc.W;
                }
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                const int32_t caps_after = runner.graph_capture_count();
                std::printf("BENCH %-34s: %.3f ms/round (%d iters, recaptures=%d)\n",
                            fc.name, ms / bench_iters, bench_iters, caps_after - caps_before);
            }
        } else {
            struct bcase { const char * name; int32_t U; int32_t W; int32_t depth; int32_t W_mtp; };
            const bcase bcases[] = {
                {"Back U=1 W=4 + MTP-3 (W_mtp=3)",         1, 4, 3, 3},
                {"Back U=2 W=4 + Joint-2 MTP-3 (W_mtp=3)", 2, 4, 3, 3},
                {"Back U=4 W=2 + Joint-4 MTP-1 (W_mtp=2)", 4, 2, 1, 2},
            };
            back_step_out outs8[8];
            int32_t       feed4[4][4] = {{10, 20, 30, 40}, {11, 21, 31, 41}, {12, 22, 32, 42}, {13, 23, 33, 43}};
            int32_t       dtoks4[4][3]{};
            sample_dist   ddists4[4][3]{};
            for (const auto & bc : bcases) {
                int32_t pos[4]   = {64, 64, 64, 64};
                int32_t wmtp[4]  = {bc.W_mtp, bc.W_mtp, bc.W_mtp, bc.W_mtp};
                int64_t spos[4]  = {66, 66, 66, 66};
                auto run_one = [&]() -> bool {
                    if (!runner.run_back_verify(bc.U, bc.W, slots4, pos, rgdp4, wgdp4, host_bnd, samps4, true, outs8, err)) {
                        return false;
                    }
                    if (bc.U == 1) {
                        return runner.run_standalone_mtp_draft(slots4[0], pos[0], feed4[0], bc.W_mtp, bc.depth,
                                                               samps4[0], spos[0], dtoks4[0], ddists4[0], err);
                    }
                    return runner.run_standalone_mtp_draft_jointN(bc.U, slots4, pos, feed4, wmtp, bc.depth,
                                                                  samps4, spos, dtoks4, ddists4, err);
                };
                for (int w = 0; w < 5; ++w) {
                    if (!run_one()) {
                        std::fprintf(stderr, "back warmup error: %s\n", err.c_str());
                        gpu_free_host(host_bnd);
                        runner.release();
                        return 1;
                    }
                    for (int u = 0; u < bc.U; ++u) { pos[u] += bc.W; spos[u] = pos[u] + 2; }
                }
                const int32_t caps_before = runner.graph_capture_count();
                const auto t0 = std::chrono::steady_clock::now();
                for (int it = 0; it < bench_iters; ++it) {
                    if (!run_one()) {
                        std::fprintf(stderr, "back bench error: %s\n", err.c_str());
                        gpu_free_host(host_bnd);
                        runner.release();
                        return 1;
                    }
                    for (int u = 0; u < bc.U; ++u) { pos[u] += bc.W; spos[u] = pos[u] + 2; }
                }
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                const int32_t caps_after = runner.graph_capture_count();
                std::printf("BENCH %-38s: %.3f ms/round (%d iters, recaptures=%d)\n",
                            bc.name, ms / bench_iters, bench_iters, caps_after - caps_before);
            }
        }
        gpu_free_host(host_bnd);
        runner.release();
        return 0;
    }

    if (cmd == "generate") {
        fnfl_load_params lp{};
        lp.model_path         = model_dir;
        lp.n_ctx              = ctx_slot * n_slots;
        lp.n_parallel         = n_slots;
        lp.config.split_layer = pp_split;
        lp.config.split_addr  = tp2_mode ? std::string("tp2") : addr;
        lp.config.split_port  = port;
        lp.config.kv_format   = fp8_kv ? "fp8_ds_mla" : "fp16";
        lp.temperature        = temp;
        if (q6k_head) setenv("MNFL_Q6K_HEAD", "1", 1);
        if (fp16_gdp) setenv("MNFL_FP16_GDP", "1", 1);
        if (no_graphs) setenv("MNFL_GRAPHS", "0", 1);
        if (mtp_depth >= 0) {
            const std::string mv = std::to_string(mtp_depth);
            setenv("MNFL_MTP", mv.c_str(), 1);
        }

        mnfl::vocab::tekken_tokenizer tok;
        std::string terr;
        const bool has_tok = tok.load_file(model_dir + "/tekken.json", &terr);

        auto read_whole_file = [](const std::string & path, std::string & out) -> bool {
            std::ifstream ifs(path, std::ios::binary);
            if (!ifs) return false;
            std::ostringstream oss;
            oss << ifs.rdbuf();
            out = oss.str();
            return true;
        };

        auto unescape_text = [](const std::string & s) -> std::string {
            std::string out;
            out.reserve(s.size());
            for (size_t i = 0; i < s.size(); ++i) {
                if (s[i] == '\\' && i + 1 < s.size()) {
                    if (s[i + 1] == 'n') { out.push_back('\n'); ++i; continue; }
                    if (s[i + 1] == 't') { out.push_back('\t'); ++i; continue; }
                }
                out.push_back(s[i]);
            }
            return out;
        };

        struct gen_case {
            std::string          label;
            float                c_temp = 0.0f;
            int32_t              c_gen  = 16;
            std::vector<int32_t> prompt;
        };
        std::vector<gen_case> cases;
        if (!suite_file.empty()) {
            std::ifstream sf(suite_file);
            if (!sf) {
                std::fprintf(stderr, "cannot open suite file: %s\n", suite_file.c_str());
                return 1;
            }
            std::string line;
            while (std::getline(sf, line)) {
                if (line.empty() || line[0] == '#') continue;
                std::vector<std::string> parts;
                size_t pos = 0;
                for (int f = 0; f < 4; ++f) {
                    const size_t bar = line.find('|', pos);
                    if (bar == std::string::npos) break;
                    parts.push_back(line.substr(pos, bar - pos));
                    pos = bar + 1;
                }
                parts.push_back(line.substr(pos));
                if (parts.size() < 5) continue;
                gen_case c{};
                c.label  = parts[0];
                c.c_temp = static_cast<float>(std::atof(parts[1].c_str()));
                c.c_gen  = std::atoi(parts[2].c_str());
                if (parts[3] == "text" && has_tok) {
                    c.prompt = tok.encode(unescape_text(parts[4]), /*add_bos=*/true, /*add_eos=*/false);
                } else if (parts[3] == "file" && has_tok) {
                    std::string ftxt;
                    if (!read_whole_file(parts[4], ftxt)) {
                        std::fprintf(stderr, "cannot open prompt file: %s\n", parts[4].c_str());
                        return 1;
                    }
                    c.prompt = tok.encode(ftxt, /*add_bos=*/true, /*add_eos=*/false);
                } else if (parts[3] == "tokens") {
                    c.prompt = parse_csv_ids(parts[4]);
                }
                cases.push_back(std::move(c));
            }
        } else {
            gen_case c{};
            c.c_temp = temp;
            c.c_gen  = n_gen;
            if (!prompt_file.empty() && has_tok) {
                std::string ftxt;
                if (!read_whole_file(prompt_file, ftxt)) {
                    std::fprintf(stderr, "cannot open prompt file: %s\n", prompt_file.c_str());
                    return 1;
                }
                c.prompt = tok.encode(ftxt, /*add_bos=*/true, /*add_eos=*/false);
            } else if (!prompt_text.empty() && has_tok) {
                c.prompt = tok.encode(prompt_text, /*add_bos=*/true, /*add_eos=*/false);
            } else {
                c.prompt = parse_csv_ids(tok_csv);
            }
            cases.push_back(std::move(c));
        }

        fnfl_model_meta meta{};
        std::string err;
        fnfl_engine * eng = fnfl_load(lp, meta, err);
        if (!eng) {
            std::fprintf(stderr, "fnfl_load error: %s\n", err.c_str());
            return 1;
        }
        for (const auto & gc : cases) {
            if (!gc.label.empty()) {
                std::printf("=== CASE: %s ===\n", gc.label.c_str());
                std::fflush(stdout);
            }
            fnfl_sampling sp{};
            sp.temperature = gc.c_temp;
            sp.max_tokens  = gc.c_gen;
            if (fnfl_set_sampling(eng, 0, sp, err) != FNFL_OK) {
                std::fprintf(stderr, "fnfl_set_sampling error: %s\n", err.c_str());
                fnfl_release(eng);
                return 1;
            }
            int32_t proc = 0;
            const auto tp0 = std::chrono::steady_clock::now();
            if (fnfl_prefill(eng, 0, gc.prompt.data(), static_cast<int32_t>(gc.prompt.size()), 0, &proc) != FNFL_OK) {
                std::fprintf(stderr, "fnfl_prefill error: %s\n", fnfl_last_error(eng).c_str());
                fnfl_release(eng);
                return 1;
            }
            const double pre_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();

            std::vector<int32_t> gen_ids;
            gen_ids.reserve(static_cast<size_t>(gc.c_gen));
            int32_t rounds      = 0;
            int32_t n_draft     = 0;
            int32_t n_acc       = 0;
            double  ss_ms       = 0.0;
            int32_t ss_rounds   = 0;
            int32_t ss_toks     = 0;
            const int32_t warm_rnds = (gc.c_gen >= 64) ? 12 : 4;
            const auto td0 = std::chrono::steady_clock::now();
            while (static_cast<int32_t>(gen_ids.size()) < gc.c_gen) {
                const auto rt0 = std::chrono::steady_clock::now();
                fnfl_step_result r{};
                if (fnfl_step(eng, 0, r) != FNFL_OK) {
                    std::fprintf(stderr, "\nfnfl_step error: %s\n", fnfl_last_error(eng).c_str());
                    fnfl_release(eng);
                    return 1;
                }
                const double r_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - rt0).count();
                ++rounds;
                n_draft += r.n_draft;
                n_acc   += r.n_draft_accepted;
                for (int32_t j = 0; j < r.n_tokens; ++j) gen_ids.push_back(r.tokens[j]);
                if (rounds > warm_rnds) {
                    ss_ms += r_ms;
                    ++ss_rounds;
                    ss_toks += r.n_tokens;
                }
                if (r.end) break;
            }
            const double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
            const int32_t n_out = static_cast<int32_t>(gen_ids.size());

            std::printf("mode=%s prompt=%zu prefill=%.2f ms (%.1f tok/s) | total: %d tok / %d rnds (%.2f tok/rnd, %.2f ms/rnd, %.2f tok/s) | steady(r>%d): %d tok / %d rnds (%.2f tok/rnd, %.2f ms/rnd, %.2f ms/tok, %.2f tok/s) | mtp_acc=%d/%d (%.1f%%)\n",
                        fnfl_is_split(eng) ? "PP2xTP2" : "TP2-standalone",
                        gc.prompt.size(), pre_ms, (pre_ms > 0.0) ? (1000.0 * gc.prompt.size() / pre_ms) : 0.0,
                        n_out, rounds, (rounds > 0) ? (static_cast<double>(n_out) / rounds) : 0.0,
                        (rounds > 0) ? (dec_ms / rounds) : 0.0,
                        (dec_ms > 0.0) ? (1000.0 * n_out / dec_ms) : 0.0,
                        warm_rnds, ss_toks, ss_rounds,
                        (ss_rounds > 0) ? (static_cast<double>(ss_toks) / ss_rounds) : 0.0,
                        (ss_rounds > 0) ? (ss_ms / ss_rounds) : 0.0,
                        (ss_toks > 0) ? (ss_ms / ss_toks) : 0.0,
                        (ss_ms > 0.0) ? (1000.0 * ss_toks / ss_ms) : 0.0,
                        n_acc, n_draft, (n_draft > 0) ? (100.0 * n_acc / n_draft) : 0.0);
            std::printf("generated_ids:");
            for (int32_t id : gen_ids) std::printf(" %d", id);
            std::printf("\n");
            if (has_tok) {
                std::printf("generated_text: %s\n", tok.decode(gen_ids, mnfl::vocab::special_token_policy::KEEP).c_str());
            }
            std::fflush(stdout);
        }
        fnfl_release(eng);
        return 0;
    }

    std::fprintf(stderr, "unknown command: %s\n", cmd.c_str());
    return 2;
}
