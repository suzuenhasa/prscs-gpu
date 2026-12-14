#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace prscs {

static constexpr int MAX_BLOCK_P = 512;

struct LdBlockData {
    int n_blocks = 0;
    int total_snps = 0;
    std::vector<int32_t> blk_p;       // [n_blocks] SNPs per LD block (<= MAX_BLOCK_P)
    std::vector<int32_t> blk_snp_off; // [n_blocks] starting SNP offset
    std::vector<uint64_t> blk_mat_off;// [n_blocks] starting offset in ld_mats
    std::vector<float> ld_mats;       // concatenated p_k x p_k symmetric LD matrices
    std::vector<float> beta_hat;      // [total_snps] marginal GWAS standardized effect sizes
};

struct PrscsParams {
    double n_gwas = 100000.0; // GWAS sample size
    double a = 1.0;           // PRS-CS continuous-shrinkage shape a (default 1.0 -> exact GIG(+1/2)!)
    double b = 0.5;           // PRS-CS shape b (default 0.5)
    double phi = 1e-2;        // global shrinkage phi (if phi <= 0 -> PRS-CS-auto!)
    int n_iter = 1000;        // total Gibbs iterations
    int n_burnin = 500;       // burn-in iterations
    int thin = 1;             // thinning interval
    uint64_t seed = 20261213ULL;
    bool use_hilo = false;    // pure FP32/Hi-Lo GPU RNG kernel (0 .f64 PTX ops!)
};

struct PrscsStats {
    int n_blocks = 0;
    int total_snps = 0;
    int n_iter = 0;
    double final_sigma2 = 1.0;
    double final_phi = 0.01;
    double ms_h2d = 0.0;
    double ms_gpu_gibbs = 0.0;
    double ms_d2h = 0.0;
    double ms_total = 0.0;
};

// Zero-dependency CUDA batched Cholesky + exact GIG/Gamma/Normal PRS-CS Gibbs Sampler!
PrscsStats gpu_run_prscs(const LdBlockData& data,
                         const PrscsParams& params,
                         std::vector<float>& beta_post_out);

// Exact multi-threaded C++ CPU reference (for posterior correlation verification & benchmarking!)
PrscsStats cpu_run_prscs(const LdBlockData& data,
                         const PrscsParams& params,
                         std::vector<float>& beta_post_out,
                         int n_threads = 1);

// Load real human LD blocks from a real 1000 Genomes VCF (.vcf.gz) & simulate realistic GWAS + held-out test cohort!
struct Real1kgValidation {
    LdBlockData blocks;
    std::vector<float> true_beta;
    std::vector<float> test_X; // [n_test * total_snps] standardized genotypes
    std::vector<float> test_y; // [n_test] true held-out phenotypes
    int n_test = 0;
};
Real1kgValidation load_real_1kg_ld_and_sim_gwas(const std::string& vcf_gz,
                                                int block_size = 128,
                                                int max_blocks = 64,
                                                double h2 = 0.5,
                                                double pi_causal = 0.02,
                                                double n_gwas = 50000.0,
                                                uint64_t seed = 42);

} // namespace prscs
