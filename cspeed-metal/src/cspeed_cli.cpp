#include "cspeed_metal/inkling2_engine.hpp"

#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    std::string pack_path = "/Users/arindamsarkarcogitx/Desktop/local_model_exps/models/inkling2-mini-m5-q4e3.cspeed";
    std::string shader_path = "/Users/arindamsarkarcogitx/Desktop/local_model_exps/cspeed-metal/shaders/inkling2_native.metal";
    uint32_t max_new_tokens = 128;
    uint32_t max_seq = 4096;
    std::vector<int32_t> prompt_ids = {1, 2, 3, 4, 5, 6, 7, 8};

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--pack" && i + 1 < argc) pack_path = argv[++i];
        else if (a == "--shader" && i + 1 < argc) shader_path = argv[++i];
        else if (a == "--max-tokens" && i + 1 < argc) max_new_tokens = std::stoul(argv[++i]);
        else if (a == "--max-seq" && i + 1 < argc) max_seq = std::stoul(argv[++i]);
        else if (a == "--tokens" && i + 1 < argc) {
            prompt_ids.clear();
            std::stringstream ss(argv[++i]);
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                if (!tok.empty()) prompt_ids.push_back(std::stoi(tok));
            }
        }
    }

    auto t0 = std::chrono::steady_clock::now();
    cspeed_metal::Inkling2NativeEngine engine(pack_path, shader_path, max_seq, 64);
    auto t1 = std::chrono::steady_clock::now();
    double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::cout << "[cspeed-metal-native] Device: " << engine.device_info() << "\n";
    std::cout << "[cspeed-metal-native] Cold mmap + Metal 4 compile: "
              << std::fixed << std::setprecision(1) << load_ms << " ms\n";

    // Warmup 1 step so OS pages in mmap weights cleanly
    engine.reset();
    engine.forward(prompt_ids, false, false);
    engine.decode_one(prompt_ids.back(), false);

    // Print per-stage GPU profile breakdown
    std::cout << engine.profile_decode_step(prompt_ids.back()) << std::flush;

    // Timed greedy generation
    auto st = engine.generate_greedy(prompt_ids, max_new_tokens, false);
    std::cout << "[cspeed-metal-native] Prefill: " << st.prompt_tokens << " tok in "
              << std::setprecision(2) << st.prefill_ms << " ms (" << st.prefill_tps << " tok/s)\n";
    std::cout << "[cspeed-metal-native] Decode:  " << st.generated_tokens << " tok in "
              << st.decode_ms << " ms -> " << std::setprecision(2) << st.decode_tps
              << " tok/s (avg GPU=" << st.avg_gpu_ms << " ms/tok, host overhead="
              << ((st.decode_ms / std::max(1u, st.generated_tokens - 1u)) - st.avg_gpu_ms)
              << " ms/tok)\n";

    // Measure native speculative verify latencies (T=4, T=5, T=6, T=8)
    for (uint32_t tv : {4u, 5u, 6u, 8u}) {
        std::vector<int32_t> blk(tv, 42);
        engine.reset();
        engine.forward(prompt_ids, false, false);
        engine.forward(blk, true, true); // warmup
        double sum_wall = 0, sum_gpu = 0;
        constexpr int N = 6;
        for (int i = 0; i < N; ++i) {
            auto vst = engine.forward(blk, true, true);
            sum_wall += vst.wall_ms;
            sum_gpu += vst.gpu_ms;
        }
        std::cout << "[cspeed-metal-native] Verify T=" << tv
                  << ": wall=" << (sum_wall / N) << " ms (gpu=" << (sum_gpu / N) << " ms)\n";
    }
    std::cout << "[cspeed-metal-native] First 16 output tokens:";
    for (size_t i = 0; i < std::min<size_t>(16, st.output_tokens.size()); ++i) {
        std::cout << " " << st.output_tokens[i];
    }
    std::cout << "\n";
    return 0;
}
