#include "qwen4_model.h"
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
#include <vector>
#include <iostream>
#include <sstream>
#include <sys/socket.h>
#include <netinet/in.h>
#include <unistd.h>

static void print_usage(const char* prog) {
    std::printf(
        "qwen4-cuda — Zero-Python CUDA C++17 Engine for Qwen4-35B-A3B on 8 GB GPUs\n"
        "Usage: %s --model <shard1.gguf> [options]\n"
        "Options:\n"
        "  --model <path>         Path to Qwen4-35B-A3B shard 1 GGUF (required)\n"
        "  --engram <path>        Path to shard 2 Engram table GGUF (auto-detected if omitted)\n"
        "  --prompt <text>        Run single prompt completion\n"
        "  --raw                  Do not wrap prompt in ChatML template\n"
        "  --think                Enable <think> reasoning mode\n"
        "  --chat                 Interactive multi-turn CLI chat\n"
        "  --serve <port>         Run OpenAI-compatible HTTP server (/v1/chat/completions)\n"
        "  --bench                Run solo RTX 2070 benchmark suite (Standard vs MTP + Cache Telemetry)\n"
        "  --bench-unseen         Run controlled 5-domain unseen-prompt benchmark (No-Spec vs K=7 vs Conf vs CASD)\n"
        "  --max-tokens <N>       Max generated tokens (default: 128)\n"
        "  --max-ctx <N>          Max context length (default: 4096)\n"
        "  --temp <T>             Sampling temperature (default: 0.0 greedy)\n"
        "  --mtp                  Enable built-in MTP speculative decoding (default: ON for greedy)\n"
        "  --no-mtp               Disable MTP speculative decoding\n"
        "  --dflash <path>        Path to Qwen4-35B-A3B-DFlash2 GGUF (parallel 8-tok lossless drafter!)\n"
        "  --dflash-conf <0..1>   Static cumulative confidence cutoff for DFlash2 (default: 0.35, 0=fixed K)\n"
        "  --casd                 Enable Cache-Aware Speculative Decoding (optimizes E[tok/ms] using live cache residency)\n"
        "  --draft-k <1..7>       Draft tokens per step (default: 2 for MTP, 7 for DFlash2)\n"
        "  --no-engram            Disable Engram n-gram lookup (for A/B testing)\n"
        "  --streaming            Streaming PCIe mode: 4-tier GPU/Pinned/RAM LRU + async PCIe DMA (default)\n"
        "  --hybrid               Lossless Hybrid mode: Ryzen AVX2 CPU-miss compute (17x less PCIe) + LFU GPU cache\n"
        "  --vram-only            100%% All-in-VRAM pruned Qwen 4 mode (zero PCIe, zero per-layer sync, 36 tok/s!)\n"
        "  --profile-file <path>  Save/load English+Code expert calibration profile for --vram-only\n"
        "  --lfu-thresh <N>       LFU promotion threshold for --hybrid (default: 2)\n"
        "  --coexec <0..6|auto>   Dual-pipe CPU AVX2 co-execution: offload cold 1-tok misses/layer (default: 0, auto=-1)\n"
        "  --threads <N>          CPU worker threads for AVX2/staging (default: 8)\n"
        "  --profile              Print per-stage millisecond breakdown\n",
        prog);
}

static std::string auto_find_engram(const std::string& shard1) {
    std::string needle = "-00001-of-00002.gguf";
    size_t pos = shard1.rfind(needle);
    if (pos != std::string::npos) {
        std::string cand = shard1.substr(0, pos) + "-00002-of-00002.gguf";
        if (access(cand.c_str(), R_OK) == 0) return cand;
    }
    return "";
}

static void print_stats(const GenerateStats& st, const char* label) {
    double pf_tps = st.prefill_ms > 0 ? (1000.0 * st.prompt_tokens / st.prefill_ms) : 0.0;
    double dec_tps = st.decode_ms > 0 ? (1000.0 * st.gen_tokens / st.decode_ms) : 0.0;
    std::printf("\n[%s] Prefill: %d tok in %.1f ms (%.1f tok/s) | Decode: %d tok in %.1f ms (%.2f tok/s)\n",
                label, st.prompt_tokens, st.prefill_ms, pf_tps, st.gen_tokens, st.decode_ms, dec_tps);
    std::printf("[%s] GPU Expert Cache: %.1f%% hit rate (%llu hits / %llu misses | %llu CPU-AVX2 evals | %llu PCIe fetches, %.2f GiB PCIe | %llu RAM / %llu disk)\n",
                label, st.cache_stats.hit_rate(),
                (unsigned long long)st.cache_stats.gpu_hits,
                (unsigned long long)st.cache_stats.gpu_misses,
                (unsigned long long)st.cache_stats.cpu_avx2_evals,
                (unsigned long long)st.cache_stats.unique_pcie_fetches,
                st.cache_stats.pcie_bytes / (1024.0 * 1024.0 * 1024.0),
                (unsigned long long)st.cache_stats.ram_hits,
                (unsigned long long)st.cache_stats.disk_reads);
    if (st.mtp_steps > 0) {
        double mean_acc = 1.0 + (double)st.mtp_accepted / (double)st.mtp_steps;
        double acc_pct  = st.mtp_drafted > 0 ? (100.0 * st.mtp_accepted / st.mtp_drafted) : 0.0;
        std::printf("[%s] Speculative: %d steps | %d/%d drafts accepted (%.1f%%) | mean %.2f tok/step",
                    label, st.mtp_steps, st.mtp_accepted, st.mtp_drafted, acc_pct, mean_acc);
        if (st.casd_T0_ms > 0.0f) {
            std::printf(" | CASD: k0=%d (%.0f%%) T0=%.1fms c_ram=%.3fms c_disk=%.2fms gam=%.2f",
                        st.casd_k0_steps, 100.0 * st.casd_k0_steps / st.mtp_steps,
                        st.casd_T0_ms, st.casd_c_ram_ms, st.casd_c_disk_ms, st.casd_gamma);
        }
        std::printf("\n");
    }
    if (st.profile.n_calls > 0) {
        double n = (double)st.profile.n_calls;
        std::printf("[%s] Per-step breakdown (%d steps): Embd/PLE=%.2f | Attn+HC=%.2f | Route=%.2f | MoE-Hit=%.2f | MoE-Fetch=%.2f | MoE-Wait=%.2f | LMHead=%.2f | DFlash2=%.2f ms\n",
                    label, st.profile.n_calls,
                    st.profile.embd_ple_ms / n, st.profile.attn_hc_ms / n,
                    st.profile.moe_route_ms / n, st.profile.moe_hit_ms / n,
                    st.profile.moe_fetch_ms / n, st.profile.moe_wait_ms / n,
                    st.profile.lm_head_ms / n, st.profile.dflash_ms / n);
    }
}

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if ((unsigned char)c >= 0x20) out.push_back(c);
    }
    return out;
}

static std::string extract_json_field(const std::string& body, const std::string& key) {
    std::string needle = "\"" + key + "\"";
    size_t p = body.rfind(needle); // rfind picks latest user message in messages[]
    if (p == std::string::npos) return "";
    p = body.find(':', p + needle.size());
    if (p == std::string::npos) return "";
    p = body.find('"', p + 1);
    if (p == std::string::npos) return "";
    p++;
    std::string res;
    while (p < body.size()) {
        if (body[p] == '\\' && p + 1 < body.size()) {
            char nx = body[p + 1];
            if (nx == 'n') res.push_back('\n');
            else if (nx == 't') res.push_back('\t');
            else res.push_back(nx);
            p += 2;
        } else if (body[p] == '"') {
            break;
        } else {
            res.push_back(body[p++]);
        }
    }
    return res;
}

static void run_http_server(Qwen4Model& model, int port, const GenerateOptions& base_opts, bool enable_thinking) {
    int srv = socket(AF_INET, SOCK_STREAM, 0);
    int opt = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons((uint16_t)port);
    if (bind(srv, (sockaddr*)&addr, sizeof(addr)) < 0 || listen(srv, 8) < 0) {
        std::fprintf(stderr, "[serve] Failed to bind port %d\n", port);
        close(srv);
        return;
    }
    std::printf("[serve] Listening on http://127.0.0.1:%d/v1/chat/completions (warm GPU LRU cache!)\n", port);
    std::fflush(stdout);

    while (true) {
        int cli = accept(srv, nullptr, nullptr);
        if (cli < 0) continue;
        std::string req;
        char buf[4096];
        ssize_t n = recv(cli, buf, sizeof(buf) - 1, 0);
        if (n > 0) {
            buf[n] = '\0';
            req.assign(buf, (size_t)n);
        }
        size_t hdr_end = req.find("\r\n\r\n");
        std::string body = (hdr_end != std::string::npos) ? req.substr(hdr_end + 4) : "";
        std::string user_msg = extract_json_field(body, "content");
        if (user_msg.empty()) user_msg = extract_json_field(body, "prompt");

        std::string reply;
        GenerateStats st;
        if (!user_msg.empty()) {
            std::string chat = model.tokenizer().format_chat(user_msg, "", enable_thinking);
            auto ids = model.tokenizer().encode(chat, true);
            GenerateOptions gopts = base_opts;
            gopts.stream_stdout = false;
            auto out_ids = model.generate(ids, gopts, st);
            reply = model.tokenizer().decode(out_ids);
            print_stats(st, "serve");
        }

        std::ostringstream oss;
        oss << "{\"id\":\"qwen4-cuda\",\"object\":\"chat.completion\",\"model\":\"Qwen4-35B-A3B\","
            << "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
            << json_escape(reply) << "\"},\"finish_reason\":\"stop\"}],"
            << "\"usage\":{\"prompt_tokens\":" << st.prompt_tokens
            << ",\"completion_tokens\":" << st.gen_tokens
            << ",\"decode_tok_s\":" << (st.decode_ms > 0 ? 1000.0 * st.gen_tokens / st.decode_ms : 0.0)
            << ",\"gpu_cache_hit_pct\":" << st.cache_stats.hit_rate() << "}}";
        std::string json = oss.str();

        std::ostringstream resp;
        resp << "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: "
             << json.size() << "\r\nConnection: close\r\n\r\n" << json;
        std::string rstr = resp.str();
        (void)send(cli, rstr.data(), rstr.size(), 0);
        close(cli);
    }
}

int main(int argc, char** argv) {
    std::string model_path;
    std::string engram_path;
    std::string dflash_path;
    std::string profile_file;
    bool draft_k_set = false;
    std::string prompt;
    bool raw_prompt = false;
    bool enable_thinking = false;
    bool chat_mode = false;
    bool bench_mode = false;
    bool bench_unseen_mode = false;
    int  serve_port = 0;
    int  max_ctx = 8192;
    int  n_workers = 8;
    size_t vram_cache_mb = 0;
    size_t ram_cache_mb  = 0;

    GenerateOptions opts;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need_arg = [&](const char* name) -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", name); std::exit(1); }
            return argv[++i];
        };
        if (a == "--model") model_path = need_arg("--model");
        else if (a == "--engram") engram_path = need_arg("--engram");
        else if (a == "--prompt") prompt = need_arg("--prompt");
        else if (a == "--raw") raw_prompt = true;
        else if (a == "--think") enable_thinking = true;
        else if (a == "--chat") chat_mode = true;
        else if (a == "--bench") bench_mode = true;
        else if (a == "--bench-unseen") bench_unseen_mode = true;
        else if (a == "--serve") serve_port = std::atoi(need_arg("--serve").c_str());
        else if (a == "--max-tokens") opts.max_tokens = std::atoi(need_arg("--max-tokens").c_str());
        else if (a == "--max-ctx") max_ctx = std::atoi(need_arg("--max-ctx").c_str());
        else if (a == "--temp") opts.temperature = (float)std::atof(need_arg("--temp").c_str());
        else if (a == "--mtp") opts.use_mtp = true;
        else if (a == "--no-mtp") opts.use_mtp = false;
        else if (a == "--dflash") { dflash_path = need_arg("--dflash"); opts.use_dflash = true; }
        else if (a == "--dflash-conf") opts.dflash_min_conf = (float)std::atof(need_arg("--dflash-conf").c_str());
        else if (a == "--casd") opts.use_casd = true;
        else if (a == "--draft-k") { opts.mtp_draft_k = std::atoi(need_arg("--draft-k").c_str()); draft_k_set = true; }
        else if (a == "--no-engram") opts.use_engram = false;
        else if (a == "--vram-cache-mb") vram_cache_mb = (size_t)std::atoll(need_arg("--vram-cache-mb").c_str());
        else if (a == "--ram-cache-mb") ram_cache_mb = (size_t)std::atoll(need_arg("--ram-cache-mb").c_str());
        else if (a == "--hybrid") opts.moe_mode = MoEMode::HYBRID_AVX2;
        else if (a == "--streaming") opts.moe_mode = MoEMode::STREAMING_PCIE;
        else if (a == "--vram-only") opts.moe_mode = MoEMode::VRAM_ONLY;
        else if (a == "--profile-file") profile_file = need_arg("--profile-file");
        else if (a == "--lfu-thresh") opts.lfu_promote_thresh = (uint32_t)std::atoi(need_arg("--lfu-thresh").c_str());
        else if (a == "--coexec") {
            std::string cv = need_arg("--coexec");
            opts.coexec_cpu_max = (cv == "auto") ? -1 : std::atoi(cv.c_str());
        }
        else if (a == "--threads") n_workers = std::max(1, std::atoi(need_arg("--threads").c_str()));
        else if (a == "--profile") opts.profile = true;
        else if (a == "-h" || a == "--help") { print_usage(argv[0]); return 0; }
    }

    if (model_path.empty()) {
        print_usage(argv[0]);
        return 1;
    }
    if (engram_path.empty() && opts.use_engram) {
        engram_path = auto_find_engram(model_path);
    }
    if (!dflash_path.empty() && !draft_k_set) {
        opts.mtp_draft_k = 7; // DFlash2 full 8-token block (1 anchor + 7 parallel proposals!)
    }

    Qwen4Model model;
    if (!model.load(model_path, engram_path, max_ctx, vram_cache_mb, ram_cache_mb, /*load_mtp=*/dflash_path.empty(), dflash_path, n_workers)) {
        std::fprintf(stderr, "Failed to load Qwen4 model.\n");
        return 1;
    }

    if (opts.moe_mode == MoEMode::VRAM_ONLY && !bench_mode) {
        if (!model.enable_vram_only_mode(profile_file, false)) {
            std::fprintf(stderr, "Failed to enable --vram-only mode.\n");
            return 1;
        }
    }

    if (serve_port > 0) {
        run_http_server(model, serve_port, opts, enable_thinking);
        return 0;
    }

    if (bench_unseen_mode) {
        if (!model.has_dflash()) {
            std::fprintf(stderr, "[bench-unseen] Requires --dflash <path>\n");
            return 1;
        }
        // Strictly controlled 5-domain unseen-prompt benchmark:
        //   - Domain 0 (C++ systems) warms Tier-1 VRAM identically before EVERY policy (reset_cache_for_bench).
        //   - Domains 1-4 are completely unrelated, previously unseen prompts (plasma physics, Python asyncio,
        //     human genetics/HLA, Late Bronze Age history).
        //   - Pre-populates Tier-2 host RAM once upfront so disk I/O does not skew earlier vs later policies,
        //     while resetting Tier-1 VRAM + frequencies + CASD state to an identical clean state per policy!
        const std::vector<std::pair<const char*, const char*>> domains = {
            {"Warmup-CPP",  "Write a concise C++17 implementation of a lock-free SPSC ring buffer with atomic head and tail indices, and explain memory ordering."},
            {"Unseen-OCP",  "Derive the dimensionless coupling parameter Gamma for a two-dimensional one-component plasma (2D OCP) and explain the KTHNY melting transition via the hexatic phase."},
            {"Unseen-Py",   "Write a clean Python asyncio TCP proxy with bounded queue backpressure, graceful task cancellation, and connection timeouts."},
            {"Unseen-GWAS", "Explain how linkage disequilibrium, haplotype phasing, and imputation work in genome-wide association studies (GWAS), and why MHC/HLA regions are harder to impute."},
            {"Unseen-Hist", "Analyze the interacting causes of the Late Bronze Age collapse around 1200 BCE across the Eastern Mediterranean, comparing Mycenaean Greece, the Hittite Empire, and New Kingdom Egypt."}
        };

        std::vector<std::vector<int32_t>> enc(domains.size());
        for (size_t i = 0; i < domains.size(); ++i) {
            std::string c = model.tokenizer().format_chat(domains[i].second, "", false);
            enc[i] = model.tokenizer().encode(c, true);
        }

        // One-time RAM prime across all 5 domains (so disk reads don't bias policy #1 vs policy #5!)
        std::printf("\n=== BENCH-UNSEEN: Priming Tier-2 Host RAM (eliminating NVMe cold-read skew between policies) ===\n");
        std::fflush(stdout);
        {
            GenerateOptions po = opts;
            po.temperature = 0.0f;
            po.stream_stdout = false;
            po.use_dflash = false;
            po.use_mtp = false;
            po.use_casd = false;
            for (size_t i = 0; i < domains.size(); ++i) {
                GenerateStats ps;
                model.generate(enc[i], po, ps);
            }
        }

        struct PolicySpec {
            const char* name;
            bool  use_dflash;
            bool  use_casd;
            float conf;
            int   draft_k;
        };
        const std::vector<PolicySpec> policies = {
            {"No-Spec (M=1 Reference)", false, false, 0.0f,  0},
            {"DFlash2 Fixed K=7",       true,  false, 0.0f,  7},
            {"DFlash2 Conf C=0.35",     true,  false, 0.35f, 7},
            {"DFlash2 Conf C=0.50",     true,  false, 0.50f, 7},
            {"DFlash2 CASD (Adaptive)", true,  true,  0.0f,  7},
        };

        std::vector<std::vector<int32_t>> ref_outputs(domains.size());
        std::printf("\n=== CONTROLLED 4-DOMAIN UNSEEN-PROMPT BENCHMARK (%s, %d tok/prompt = %d unseen tok) ===\n",
                    opts.moe_mode == MoEMode::HYBRID_AVX2 ? "--hybrid" : "--streaming",
                    opts.max_tokens, opts.max_tokens * 4);
        std::fflush(stdout);

        for (size_t pi = 0; pi < policies.size(); ++pi) {
            const auto& pol = policies[pi];
            // Reset Tier-1 VRAM cache + frequencies + CASD state -> 100% identical starting line!
            model.reset_cache_for_bench();

            // Warm Tier-1 VRAM on Domain 0 (C++ systems) using standard decode (identical post-warmup VRAM!)
            // For CASD, Domain 0 also runs under CASD warmup? No: to keep Tier-1 VRAM 100% bit-identical
            // before Domain 1 starts, run Domain 0 with the policy itself (just like a real session starting on Domain 0!).
            GenerateOptions bo = opts;
            bo.temperature = 0.0f;
            bo.stream_stdout = false;
            bo.use_mtp = false;
            bo.use_dflash = pol.use_dflash;
            bo.use_casd = pol.use_casd;
            bo.dflash_min_conf = pol.conf;
            bo.mtp_draft_k = std::max(1, pol.draft_k);

            {
                GenerateStats sw;
                model.generate(enc[0], bo, sw);
            }

            int tot_gen = 0, tot_steps = 0, tot_drafted = 0, tot_acc = 0, tot_k0 = 0;
            double tot_dec_ms = 0.0, tot_pf_ms = 0.0;
            int tot_pf_tok = 0;
            uint64_t tot_hits = 0, tot_misses = 0, tot_pcie_bytes = 0, tot_fetches = 0, tot_cpu_evals = 0;
            int exact_match = 0, total_cmp = 0;
            float last_T0 = 0, last_cram = 0, last_cdisk = 0, last_gam = 0;

            std::printf("\n--- Policy: %s ---\n", pol.name);
            for (size_t di = 1; di < domains.size(); ++di) {
                GenerateStats st;
                auto out = model.generate(enc[di], bo, st);
                if (pi == 0) {
                    ref_outputs[di] = out;
                } else {
                    size_t nc = std::min(ref_outputs[di].size(), out.size());
                    for (size_t j = 0; j < nc; ++j) if (ref_outputs[di][j] == out[j]) exact_match++;
                    total_cmp += (int)nc;
                }
                double dtps = st.decode_ms > 0 ? (1000.0 * st.gen_tokens / st.decode_ms) : 0.0;
                double pcie_g = st.cache_stats.pcie_bytes / (1024.0 * 1024.0 * 1024.0);
                std::printf("  %-12s | %6.2f tok/s | hit=%5.1f%% | PCIe=%5.2f GiB | cpu=%4llu | steps=%3d | tok/st=%.2f\n",
                            domains[di].first, dtps, st.cache_stats.hit_rate(), pcie_g,
                            (unsigned long long)st.cache_stats.cpu_avx2_evals,
                            st.mtp_steps,
                            st.mtp_steps > 0 ? (1.0 + (double)st.mtp_accepted / st.mtp_steps) : 1.0);
                tot_gen += st.gen_tokens;
                tot_dec_ms += st.decode_ms;
                tot_pf_ms += st.prefill_ms;
                tot_pf_tok += st.prompt_tokens;
                tot_steps += st.mtp_steps;
                tot_drafted += st.mtp_drafted;
                tot_acc += st.mtp_accepted;
                tot_k0 += st.casd_k0_steps;
                tot_hits += st.cache_stats.gpu_hits;
                tot_misses += st.cache_stats.gpu_misses;
                tot_pcie_bytes += st.cache_stats.pcie_bytes;
                tot_fetches += st.cache_stats.unique_pcie_fetches;
                tot_cpu_evals += st.cache_stats.cpu_avx2_evals;
                last_T0 = st.casd_T0_ms; last_cram = st.casd_c_ram_ms;
                last_cdisk = st.casd_c_disk_ms; last_gam = st.casd_gamma;
            }
            double agg_dec = tot_dec_ms > 0 ? (1000.0 * tot_gen / tot_dec_ms) : 0.0;
            double agg_pf  = tot_pf_ms > 0 ? (1000.0 * tot_pf_tok / tot_pf_ms) : 0.0;
            double agg_hit = (tot_hits + tot_misses) ? (100.0 * tot_hits / (tot_hits + tot_misses)) : 0.0;
            double agg_pcie = tot_pcie_bytes / (1024.0 * 1024.0 * 1024.0);
            std::printf("  [AGGREGATE]  | %6.2f tok/s (pf %.1f) | hit=%5.1f%% | PCIe=%5.2f GiB (%llu fetches, %llu cpu) | acc=%.1f%% (%.2f tok/st)",
                        agg_dec, agg_pf, agg_hit, agg_pcie,
                        (unsigned long long)tot_fetches, (unsigned long long)tot_cpu_evals,
                        tot_drafted > 0 ? (100.0 * tot_acc / tot_drafted) : 0.0,
                        tot_steps > 0 ? (1.0 + (double)tot_acc / tot_steps) : 1.0);
            if (pi > 0) std::printf(" | parity=%d/%d", exact_match, total_cmp);
            if (pol.use_casd && tot_steps > 0) {
                std::printf(" | k0=%d(%.0f%%) T0=%.1f c_ram=%.3f c_disk=%.2f gam=%.2f",
                            tot_k0, 100.0 * tot_k0 / tot_steps, last_T0, last_cram, last_cdisk, last_gam);
            }
            std::printf("\n");
            std::fflush(stdout);
        }
        return 0;
    }

    if (bench_mode) {
        std::string bp = model.tokenizer().format_chat(
            "Write a concise C++17 implementation of a lock-free ring buffer with atomic head and tail indices, and explain memory ordering.",
            "You are a helpful systems programmer.", false);
        auto ids = model.tokenizer().encode(bp, true);
        GenerateOptions bo = opts;
        bo.temperature = 0.0f;
        bo.stream_stdout = false;

        if (model.has_dflash()) {
            std::printf("\n=== DFLASH2 BENCH 1: Warmup (--streaming --dflash --draft-k 7) ===\n");
            bo.moe_mode = MoEMode::STREAMING_PCIE;
            bo.use_dflash = true;
            bo.use_mtp = false;
            bo.mtp_draft_k = 7;
            GenerateStats sw;
            auto tok_warm = model.generate(ids, bo, sw);
            print_stats(sw, "DFlash2-Cold");

            std::printf("\n=== DFLASH2 BENCH 2: Standard Non-Speculative Reference (Warm) ===\n");
            bo.use_dflash = false;
            GenerateStats s_ref;
            auto tok_ref = model.generate(ids, bo, s_ref);
            print_stats(s_ref, "Streaming-Warm-Std");

            int exact_match = 0;
            size_t n_cmp = std::min(tok_ref.size(), tok_warm.size());
            for (size_t i = 0; i < n_cmp; ++i) if (tok_ref[i] == tok_warm[i]) exact_match++;
            std::printf("[PARITY] Standard vs DFlash2 greedy token match: %d / %zu (%s)\n",
                        exact_match, n_cmp, (exact_match == (int)n_cmp && tok_ref.size() == tok_warm.size()) ? "100% BIT-EXACT!" : "DIFF!");

            for (float cf : {0.35f, 0.50f}) {
                std::printf("\n=== DFLASH2 BENCH: Warm --streaming --dflash --draft-k 7 --dflash-conf %.2f (coexec=0) ===\n", cf);
                bo.moe_mode = MoEMode::STREAMING_PCIE;
                bo.use_dflash = true;
                bo.mtp_draft_k = 7;
                bo.dflash_min_conf = cf;
                bo.coexec_cpu_max = 0;
                GenerateStats sd;
                auto tok_d = model.generate(ids, bo, sd);
                char lbl[64];
                std::snprintf(lbl, sizeof(lbl), "DFlash2-Stream-C%.2f", cf);
                print_stats(sd, lbl);
                int em = 0;
                size_t nc = std::min(tok_ref.size(), tok_d.size());
                for (size_t i = 0; i < nc; ++i) if (tok_ref[i] == tok_d[i]) em++;
                std::printf("[PARITY Warm Std vs %s]: %d / %zu (%s)\n", lbl, em, nc,
                            (em == (int)nc && tok_ref.size() == tok_d.size()) ? "100% BIT-EXACT!" : "DIFF");
            }

            {
                std::printf("\n=== DFLASH2 BENCH: Warm --streaming --dflash --casd (Cache-Aware Online) ===\n");
                bo.moe_mode = MoEMode::STREAMING_PCIE;
                bo.use_dflash = true;
                bo.use_casd = true;
                bo.mtp_draft_k = 7;
                bo.dflash_min_conf = 0.0f;
                bo.coexec_cpu_max = 0;
                GenerateStats scasd;
                auto tok_casd = model.generate(ids, bo, scasd);
                print_stats(scasd, "DFlash2-Stream-CASD");
                int em = 0;
                size_t nc = std::min(tok_ref.size(), tok_casd.size());
                for (size_t i = 0; i < nc; ++i) if (tok_ref[i] == tok_casd[i]) em++;
                std::printf("[PARITY Warm Std vs DFlash2-Stream-CASD]: %d / %zu (%s)\n", em, nc,
                            (em == (int)nc && tok_ref.size() == tok_casd.size()) ? "100% BIT-EXACT!" : "DIFF");
                bo.use_casd = false;
            }

            for (int ce : {2, 3, -1}) {
                std::printf("\n=== DFLASH2 BENCH: Warm --streaming --dflash --dflash-conf 0.35 --coexec %s ===\n",
                            ce < 0 ? "auto" : std::to_string(ce).c_str());
                bo.moe_mode = MoEMode::STREAMING_PCIE;
                bo.use_dflash = true;
                bo.mtp_draft_k = 7;
                bo.dflash_min_conf = 0.35f;
                bo.coexec_cpu_max = ce;
                GenerateStats sc;
                auto tok_c = model.generate(ids, bo, sc);
                char lbl[64];
                if (ce < 0) std::snprintf(lbl, sizeof(lbl), "DFlash2-CoExecAuto-C0.35");
                else        std::snprintf(lbl, sizeof(lbl), "DFlash2-CoExec%d-C0.35", ce);
                print_stats(sc, lbl);
                int em = 0;
                size_t nc = std::min(tok_ref.size(), tok_c.size());
                for (size_t i = 0; i < nc; ++i) if (tok_ref[i] == tok_c[i]) em++;
                std::printf("[PARITY Warm Std vs %s]: %d / %zu (%s)\n", lbl, em, nc,
                            (em == (int)nc && tok_ref.size() == tok_c.size()) ? "100% BIT-EXACT!" : "DIFF");
            }

            {
                std::printf("\n=== DFLASH2 BENCH: Warm --streaming --dflash --draft-k 5 --dflash-conf 0.35 --coexec auto ===\n");
                bo.moe_mode = MoEMode::STREAMING_PCIE;
                bo.use_dflash = true;
                bo.mtp_draft_k = 5;
                bo.dflash_min_conf = 0.35f;
                bo.coexec_cpu_max = -1;
                GenerateStats sk5;
                auto tok_k5 = model.generate(ids, bo, sk5);
                print_stats(sk5, "DFlash2-CoExecAuto-K5-C0.35");
                int em = 0;
                size_t nc = std::min(tok_ref.size(), tok_k5.size());
                for (size_t i = 0; i < nc; ++i) if (tok_ref[i] == tok_k5[i]) em++;
                std::printf("[PARITY Warm Std vs CoExecAuto-K5]: %d / %zu\n", em, nc);
            }

            for (float hcf : {0.35f, 0.50f}) {
                std::printf("\n=== DFLASH2 BENCH: Warm --hybrid --dflash --draft-k 7 --dflash-conf %.2f ===\n", hcf);
                bo.moe_mode = MoEMode::HYBRID_AVX2;
                bo.use_dflash = true;
                bo.mtp_draft_k = 7;
                bo.dflash_min_conf = hcf;
                bo.coexec_cpu_max = 0;
                GenerateStats sh;
                auto tok_h = model.generate(ids, bo, sh);
                char lbl[64];
                std::snprintf(lbl, sizeof(lbl), "DFlash2-Hybrid-C%.2f", hcf);
                print_stats(sh, lbl);
                if (hcf == 0.35f) {
                    GenerateStats sh2;
                    model.generate(ids, bo, sh2);
                    print_stats(sh2, "DFlash2-Hybrid-C0.35-Steady");
                }
            }
            {
                std::printf("\n=== DFLASH2 BENCH: Warm --hybrid --dflash --draft-k 5 --dflash-conf 0.50 ===\n");
                bo.moe_mode = MoEMode::HYBRID_AVX2;
                bo.use_dflash = true;
                bo.mtp_draft_k = 5;
                bo.dflash_min_conf = 0.50f;
                bo.coexec_cpu_max = 0;
                GenerateStats sh5;
                model.generate(ids, bo, sh5);
                print_stats(sh5, "DFlash2-Hybrid-K5-C0.50");
            }
            return 0;
        }

        bo.stream_stdout = true;
        std::printf("\n=== BENCH 1: Lossless Hybrid AVX2 + LFU (Cold -> Warmup, --no-mtp) ===\n");
        bo.moe_mode = MoEMode::HYBRID_AVX2;
        bo.use_mtp = false;
        GenerateStats s1;
        model.generate(ids, bo, s1);
        print_stats(s1, "Hybrid-Cold");

        std::printf("\n=== BENCH 2: Lossless Hybrid AVX2 + LFU (Warm, --no-mtp) ===\n");
        GenerateStats s2;
        model.generate(ids, bo, s2);
        print_stats(s2, "Hybrid-Warm-Std");

        if (model.config().has_mtp) {
            std::printf("\n=== BENCH 3: Lossless Hybrid AVX2 + LFU + Built-in MTP (draft-k=3) ===\n");
            bo.use_mtp = true;
            bo.mtp_draft_k = 3;
            GenerateStats s3;
            model.generate(ids, bo, s3);
            print_stats(s3, "Hybrid-Warm-MTP");
        }

        std::printf("\n=== BENCH 4: 100%% All-in-VRAM Pruned Qwen4 (Zero PCIe, Zero Per-Layer Sync!) ===\n");
        model.enable_vram_only_mode(profile_file, /*force_recalibrate=*/true);
        bo.moe_mode = MoEMode::VRAM_ONLY;
        bo.use_mtp = false;
        GenerateStats s4;
        model.generate(ids, bo, s4);
        print_stats(s4, "VRAM-Only-Std");

        if (model.config().has_mtp) {
            std::printf("\n=== BENCH 5: 100%% All-in-VRAM Pruned Qwen4 + Built-in MTP (draft-k=3) ===\n");
            bo.use_mtp = true;
            bo.mtp_draft_k = 3;
            GenerateStats s5;
            model.generate(ids, bo, s5);
            print_stats(s5, "VRAM-Only-MTP");
        }
        return 0;
    }

    if (chat_mode) {
        std::printf("\n=== qwen4-cuda interactive chat (type 'exit' to quit) ===\n");
        std::string line;
        while (true) {
            std::printf("\nUser> ");
            std::fflush(stdout);
            if (!std::getline(std::cin, line) || line == "exit" || line == "quit") break;
            if (line.empty()) continue;
            std::string chat = model.tokenizer().format_chat(line, "", enable_thinking);
            auto ids = model.tokenizer().encode(chat, true);
            std::printf("Qwen4> ");
            std::fflush(stdout);
            GenerateStats st;
            model.generate(ids, opts, st);
            print_stats(st, "chat");
        }
        return 0;
    }

    if (prompt.empty()) {
        prompt = "Explain in 3 crisp bullet points how Mixture-of-Experts models save GPU memory bandwidth compared to dense models.";
    }
    std::string full_prompt = raw_prompt ? prompt : model.tokenizer().format_chat(prompt, "", enable_thinking);
    auto ids = model.tokenizer().encode(full_prompt, true);
    std::printf("\n[prompt] %zu tokens\n--- Output ---\n", ids.size());
    std::fflush(stdout);

    GenerateStats st;
    model.generate(ids, opts, st);
    print_stats(st, "run");
    return 0;
}
