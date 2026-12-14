#include "common.hpp"
#include "prscs_engine.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void print_gpu_info() {
    int dev = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
        std::printf("[prscs-gpu] Device: %s (SM %d.%d, %d SMs, %.2f GB VRAM)\n",
                    prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                    static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));
    }
}

double pearson_r(const std::vector<float>& a, const std::vector<float>& b) {
    size_t n = std::min(a.size(), b.size());
    double ma = 0, mb = 0;
    for (size_t i = 0; i < n; ++i) { ma += a[i]; mb += b[i]; }
    ma /= n; mb /= n;
    double num = 0, da = 0, db = 0;
    for (size_t i = 0; i < n; ++i) {
        double xa = a[i] - ma, xb = b[i] - mb;
        num += xa * xb; da += xa * xa; db += xb * xb;
    }
    return (da > 0 && db > 0) ? (num / std::sqrt(da * db)) : 0.0;
}

double eval_prs_r2(const std::vector<float>& X, int n_test, int M,
                   const std::vector<float>& y, const std::vector<float>& w) {
    std::vector<float> prs(n_test, 0.0f);
    for (int s = 0; s < n_test; ++s) {
        double acc = 0.0;
        const float* xs = X.data() + static_cast<size_t>(s) * M;
        for (int j = 0; j < M; ++j) acc += static_cast<double>(xs[j]) * w[j];
        prs[s] = static_cast<float>(acc);
    }
    double r = pearson_r(prs, y);
    return r * r;
}

int run_validate_1kg(const prscs::CliArgs& args) {
    print_gpu_info();
    std::string vcf = args.get("vcf", "/home/suzunik/impute-gpu/data/chr22_1kg_phase3.vcf.gz");
    int bsz = args.get_i("block-size", 128);
    int nblk = args.get_i("blocks", 64);
    double n_gwas = args.get_d("n-gwas", 50000.0);

    auto val = prscs::load_real_1kg_ld_and_sim_gwas(vcf, bsz, nblk, 0.5, 0.02, n_gwas, 2026);
    int M = val.blocks.total_snps;

    prscs::PrscsParams p;
    p.n_gwas = n_gwas;
    p.phi = -1.0; // PRS-CS-auto!
    p.n_iter = 1000;
    p.n_burnin = 500;
    p.use_hilo = (args.get("precision", "fp64") == "hilo");

    std::vector<float> b_gpu, b_cpu;
    prscs::gpu_run_prscs(val.blocks, p, b_gpu); // warmup
    auto gst = prscs::gpu_run_prscs(val.blocks, p, b_gpu);
    auto cst = prscs::cpu_run_prscs(val.blocks, p, b_cpu, 8);

    // Compare held-out test-cohort prediction R^2: Raw GWAS vs P+T (|z|>2) vs PRS-CS-auto GPU vs PRS-CS-auto CPU!
    double r2_oracle = eval_prs_r2(val.test_X, val.n_test, M, val.test_y, val.true_beta);
    double r2_raw    = eval_prs_r2(val.test_X, val.n_test, M, val.test_y, val.blocks.beta_hat);
    std::vector<float> pt_w(M, 0.0f);
    float zcut = static_cast<float>(2.5 / std::sqrt(n_gwas));
    for (int j = 0; j < M; ++j) if (std::fabs(val.blocks.beta_hat[j]) >= zcut) pt_w[j] = val.blocks.beta_hat[j];
    double r2_pt     = eval_prs_r2(val.test_X, val.n_test, M, val.test_y, pt_w);
    double r2_gpu    = eval_prs_r2(val.test_X, val.n_test, M, val.test_y, b_gpu);
    double r2_cpu    = eval_prs_r2(val.test_X, val.n_test, M, val.test_y, b_cpu);
    double corr_gc   = pearson_r(b_gpu, b_cpu);

    std::printf("\n=== prscs-gpu REAL 1000G chr22 LD VALIDATION (%d blocks, %d SNPs, 1000 Gibbs iters) ===\n",
                val.blocks.n_blocks, M);
    std::printf("  Held-out Test R^2 (N=%d 1000G individuals, h2=0.50, 2%% causal):\n", val.n_test);
    std::printf("    Marginal GWAS (no LD) : R^2 = %.4f\n", r2_raw);
    std::printf("    Thresholded P+T       : R^2 = %.4f\n", r2_pt);
    std::printf("    PRS-CS-auto (GPU)     : R^2 = %.4f (%.2fx vs marginal GWAS!)\n", r2_gpu, r2_gpu / std::max(1e-6, r2_raw));
    std::printf("    PRS-CS-auto (CPU 8T)  : R^2 = %.4f\n", r2_cpu);
    std::printf("    Oracle (True beta)    : R^2 = %.4f\n", r2_oracle);
    std::printf("  GPU vs CPU Posterior r  : %.6f (phi_gpu=%.4e, phi_cpu=%.4e)\n", corr_gc, gst.final_phi, cst.final_phi);
    std::printf("  Runtime (%d blocks)     : GPU=%.1f ms | CPU 8T=%.1f ms (Speedup=%.1fx)\n",
                val.blocks.n_blocks, gst.ms_gpu_gibbs, cst.ms_total, cst.ms_total / std::max(0.01, gst.ms_gpu_gibbs));
    return (corr_gc > 0.995 && r2_gpu > r2_raw) ? 0 : 1;
}

int run_genome_bench(const prscs::CliArgs& args) {
    print_gpu_info();
    // Genome-wide Berisa-Pickrell human LD scale: 1,703 LD blocks x 128 SNPs = 217,984 SNPs x 1,000 Gibbs iters!
    int K = args.get_i("blocks", 1703);
    int P = args.get_i("block-size", 128);
    int iters = args.get_i("iters", 1000);
    int cpu_k = std::min(K, args.get_i("cpu-blocks", 64));

    prscs::LdBlockData d;
    d.n_blocks = K;
    d.total_snps = K * P;
    d.blk_p.assign(K, P);
    d.blk_snp_off.resize(K);
    d.blk_mat_off.resize(K);
    d.ld_mats.resize(static_cast<size_t>(K) * P * P);
    d.beta_hat.resize(d.total_snps);

    // Realistic Toeplitz/AR(1) human LD blocks (rho = 0.85) + GWAS effects
    std::mt19937_64 rng(999);
    std::normal_distribution<float> n01(0.0f, 0.006f);
    for (int k = 0; k < K; ++k) {
        d.blk_snp_off[k] = k * P;
        d.blk_mat_off[k] = static_cast<uint64_t>(k) * P * P;
        float* D = d.ld_mats.data() + d.blk_mat_off[k];
        for (int i = 0; i < P; ++i) {
            d.beta_hat[k * P + i] = n01(rng);
            for (int j = 0; j < P; ++j) {
                D[i * P + j] = std::pow(0.85f, static_cast<float>(std::abs(i - j)));
            }
        }
    }

    prscs::PrscsParams prm;
    prm.n_gwas = 100000.0;
    prm.phi = -1.0; // PRS-CS-auto
    prm.n_iter = iters;
    prm.n_burnin = iters / 2;
    prm.use_hilo = (args.get("precision", "fp64") == "hilo");

    // Warmup
    {
        prscs::LdBlockData w;
        w.n_blocks = 16; w.total_snps = 16 * P;
        w.blk_p.assign(16, P);
        w.blk_snp_off.assign(d.blk_snp_off.begin(), d.blk_snp_off.begin() + 16);
        w.blk_mat_off.assign(d.blk_mat_off.begin(), d.blk_mat_off.begin() + 16);
        w.ld_mats.assign(d.ld_mats.begin(), d.ld_mats.begin() + static_cast<size_t>(16 * P * P));
        w.beta_hat.assign(d.beta_hat.begin(), d.beta_hat.begin() + 16 * P);
        auto wp = prm; wp.n_iter = 20; wp.n_burnin = 10;
        std::vector<float> wb;
        prscs::gpu_run_prscs(w, wp, wb);
    }

    std::vector<float> b_gpu;
    auto gst = prscs::gpu_run_prscs(d, prm, b_gpu);

    // CPU 1T & 8T benchmark on first cpu_k blocks (extrapolated linearly across independent LD blocks!)
    prscs::LdBlockData sub;
    sub.n_blocks = cpu_k; sub.total_snps = cpu_k * P;
    sub.blk_p.assign(cpu_k, P);
    sub.blk_snp_off.assign(d.blk_snp_off.begin(), d.blk_snp_off.begin() + cpu_k);
    sub.blk_mat_off.assign(d.blk_mat_off.begin(), d.blk_mat_off.begin() + cpu_k);
    sub.ld_mats.assign(d.ld_mats.begin(), d.ld_mats.begin() + static_cast<size_t>(cpu_k) * P * P);
    sub.beta_hat.assign(d.beta_hat.begin(), d.beta_hat.begin() + cpu_k * P);

    std::vector<float> b_c1, b_c8;
    auto st1 = prscs::cpu_run_prscs(sub, prm, b_c1, 1);
    auto st8 = prscs::cpu_run_prscs(sub, prm, b_c8, 8);

    double scale = static_cast<double>(K) / static_cast<double>(cpu_k);
    double est1_s = (st1.ms_total * 1e-3) * scale;
    double est8_s = (st8.ms_total * 1e-3) * scale;
    double gpu_k_s = gst.ms_gpu_gibbs * 1e-3;
    double gpu_t_s = gst.ms_total * 1e-3;

    std::printf("\n=== prscs-gpu [%s] GENOME-WIDE BENCHMARK (%d LD blocks x %d SNPs = %d SNPs, %d Gibbs iters) ===\n",
                prm.use_hilo ? "hilo" : "fp64", K, P, d.total_snps, iters);
    std::printf("  Total Cholesky Facs : %d (%.2fM x %dx%d blocks)\n", K * iters, (K * iters) / 1e6, P, P);
    std::printf("  GPU Gibbs Kernel    : %.2f s (%.1f ms) -> %.0f Cholesky-Gibbs steps/s\n",
                gpu_k_s, gst.ms_gpu_gibbs, static_cast<double>(K * iters) / gpu_k_s);
    std::printf("  GPU + PCIe Total    : %.2f s (H2D=%.1f ms, Gibbs=%.1f ms, D2H=%.1f ms)\n",
                gpu_t_s, gst.ms_h2d, gst.ms_gpu_gibbs, gst.ms_d2h);
    std::printf("  CPU 1T (C++ -O3)    : %.2f s (%d blk) -> est %.1f s (%.1f min) | Speedup = %.1fx (kern) / %.1fx (tot)\n",
                st1.ms_total * 1e-3, cpu_k, est1_s, est1_s / 60.0, est1_s / gpu_k_s, est1_s / gpu_t_s);
    std::printf("  CPU 8T (C++ -O3)    : %.2f s (%d blk) -> est %.1f s (%.1f min) | Speedup = %.1fx (kern) / %.1fx (tot)\n",
                st8.ms_total * 1e-3, cpu_k, est8_s, est8_s / 60.0, est8_s / gpu_k_s, est8_s / gpu_t_s);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        auto args = prscs::CliArgs::parse(argc, argv);
        if (args.cmd == "validate") return run_validate_1kg(args);
        if (args.cmd == "bench") return run_genome_bench(args);
        std::printf("prscs-gpu — Zero-Dependency CUDA Bayesian PRS-CS Gibbs Sampler\n"
                    "Usage:\n"
                    "  prscs-gpu validate --vcf <chr22_1kg_phase3.vcf.gz> [--blocks 64] [--block-size 128]\n"
                    "  prscs-gpu bench    [--blocks 1703] [--block-size 128] [--iters 1000]\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
