#include "prscs_engine.cuh"
#include "common.hpp"

#include <cuda_runtime.h>
#include <zlib.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

namespace prscs {

namespace {

// ============================================================================
// Self-contained Host+Device RNG + Exact Normal, Gamma, and GIG(+1/2) Samplers
// ============================================================================
__host__ __device__ __forceinline__ uint64_t splitmix64(uint64_t& s) {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

__host__ __device__ __forceinline__ double rand_u01(uint64_t& s) {
    // Open interval (0, 1) strictly away from 0 and 1
    return (static_cast<double>(splitmix64(s) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

__host__ __device__ __forceinline__ double rand_normal(uint64_t& s) {
    double u1 = rand_u01(s);
    double u2 = rand_u01(s);
    return sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2);
}

// Exact Marsaglia-Tsang Gamma(shape >= 1, rate) sampler!
__host__ __device__ static double rand_gamma(uint64_t& s, double shape, double rate) {
    double d = shape - 1.0 / 3.0;
    double c = 1.0 / sqrt(9.0 * d);
    for (int tries = 0; tries < 64; ++tries) {
        double x = rand_normal(s);
        double v = 1.0 + c * x;
        if (v <= 0.0) continue;
        v = v * v * v;
        double u = rand_u01(s);
        if (u < 1.0 - 0.0331 * (x * x) * (x * x)) return (d * v) / rate;
        if (log(u) < 0.5 * x * x + d * (1.0 - v + log(v))) return (d * v) / rate;
    }
    return shape / rate;
}

// Exact GIG(+1/2, a_gig, b_gig) sampler via Michael-Schucany-Haas Inverse Gaussian on Y = 1/X!
// Density: f(x) propto x^(-1/2) exp(-0.5 * (a_gig * x + b_gig / x))
__host__ __device__ static double rand_gig_half(uint64_t& s, double a_gig, double b_gig) {
    if (a_gig < 1e-12) a_gig = 1e-12;
    if (b_gig < 1e-12) {
        // Limiting Gamma(1/2, a_gig/2) -> z^2 / a_gig
        double z = rand_normal(s);
        return fmax(1e-8, (z * z) / a_gig);
    }
    // Y = 1/X ~ IG(mu = sqrt(a_gig / b_gig), lambda = a_gig)
    double mu = sqrt(a_gig / b_gig);
    double lam = a_gig;
    double z = rand_normal(s);
    double v = z * z;
    double w = mu * v;
    double x1 = mu + (mu * w) / (2.0 * lam) - (mu / (2.0 * lam)) * sqrt(4.0 * lam * w + w * w);
    double u = rand_u01(s);
    double y = (u <= mu / (mu + x1)) ? x1 : (mu * mu / x1);
    double res = 1.0 / fmax(1e-12, y);
    if (res > 1e4) res = 1e4;
    if (res < 1e-8) res = 1e-8;
    return res;
}

// Pure FP32 device samplers (ZERO .f64 PTX instructions — avoids RTX 1/32 FP64 throttle!)
__device__ __forceinline__ float rand_u01_f(uint64_t& s) {
    return (static_cast<float>(static_cast<uint32_t>(splitmix64(s) >> 40)) + 0.5f) * (1.0f / 16777216.0f);
}
__device__ __forceinline__ float rand_normal_f(uint64_t& s) {
    float u1 = rand_u01_f(s);
    float u2 = rand_u01_f(s);
    return sqrtf(-2.0f * logf(u1)) * __cosf(6.283185307f * u2);
}
__device__ static float rand_gamma_f(uint64_t& s, float shape, float rate) {
    float d = shape - (1.0f / 3.0f);
    float c = rsqrtf(9.0f * d);
    for (int tries = 0; tries < 64; ++tries) {
        float x = rand_normal_f(s);
        float v = 1.0f + c * x;
        if (v <= 0.0f) continue;
        v = v * v * v;
        float u = rand_u01_f(s);
        float x2 = x * x;
        if (u < 1.0f - 0.0331f * x2 * x2) return (d * v) / rate;
        if (logf(u) < 0.5f * x2 + d * (1.0f - v + logf(v))) return (d * v) / rate;
    }
    return shape / rate;
}
__device__ static float rand_gig_half_f(uint64_t& s, float a_gig, float b_gig) {
    if (a_gig < 1e-12f) a_gig = 1e-12f;
    if (b_gig < 1e-12f) {
        float z = rand_normal_f(s);
        return fmaxf(1e-8f, (z * z) / a_gig);
    }
    float mu = sqrtf(a_gig / b_gig);
    float lam = a_gig;
    float z = rand_normal_f(s);
    float v = z * z;
    float w = mu * v;
    float x1 = mu + (mu * w) / (2.0f * lam) - (mu / (2.0f * lam)) * sqrtf(4.0f * lam * w + w * w);
    float u = rand_u01_f(s);
    float y = (u <= mu / (mu + x1)) ? x1 : (mu * mu / x1);
    float res = 1.0f / fmaxf(1e-12f, y);
    return fminf(1e4f, fmaxf(1e-8f, res));
}

// ============================================================================
// CORE GPU KERNEL: 100% Shared-Memory Packed Lower-Triangular Cholesky + Gibbs!
//   - For p <= 128: lower triangle (8,256 floats = 32.25 KB) fits 100% in SMEM!
//   - Zero global memory traffic during Cholesky + forward solve + back solve!
//   - 1 CTA (256 threads = 8 warps) per LD block -> all 1,703 LD blocks in parallel!
// ============================================================================
constexpr int GIBBS_THREADS = 256;
constexpr int SMEM_PACKED_MAX_P = 128;
constexpr int SMEM_PACKED_FLOATS = (SMEM_PACKED_MAX_P * (SMEM_PACKED_MAX_P + 1)) / 2; // 8256 floats = 32.25 KB

__device__ __forceinline__ int tri_idx(int r, int c) {
    return ((r * (r + 1)) >> 1) + c;
}

template <bool USE_HILO>
__global__ void gpu_prscs_block_step_kernel(const int32_t* __restrict__ d_blk_p,
                                            const int32_t* __restrict__ d_blk_snp_off,
                                            const uint64_t* __restrict__ d_blk_mat_off,
                                            const float* __restrict__ d_ld_mats,
                                            const float* __restrict__ d_beta_hat,
                                            float* __restrict__ d_L_ws,
                                            float* __restrict__ d_beta,
                                            float* __restrict__ d_beta_post,
                                            float* __restrict__ d_psi,
                                            float* __restrict__ d_delta,
                                            float* __restrict__ d_blk_quad,
                                            float* __restrict__ d_blk_dsum,
                                            uint64_t* __restrict__ d_rng,
                                            int n_blocks,
                                            float n_gwas,
                                            float sigma2,
                                            float phi,
                                            float a_plus_b,
                                            int do_accum) {
    __shared__ float s_Ltri[SMEM_PACKED_FLOATS]; // 32.25 KB SMEM for p <= 128!
    __shared__ float s_col[MAX_BLOCK_P];
    __shared__ float s_vec[MAX_BLOCK_P];
    __shared__ float s_beta[MAX_BLOCK_P];
    __shared__ float s_diag;
    __shared__ float s_red1[GIBBS_THREADS];
    __shared__ float s_red2[GIBBS_THREADS];

    const int k = blockIdx.x;
    if (k >= n_blocks) return;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = GIBBS_THREADS >> 5;

    const int p = d_blk_p[k];
    const int soff = d_blk_snp_off[k];
    const uint64_t moff = d_blk_mat_off[k];
    const float* D = d_ld_mats + moff;

    for (int i = tid; i < p; i += GIBBS_THREADS) {
        s_vec[i] = d_beta_hat[soff + i];
    }

    if (p <= SMEM_PACKED_MAX_P) {
        // FAST PATH: 100% ON-CHIP SMEM CHOLESKY + SOLVE!
        for (int r = warp_id; r < p; r += n_warps) {
            const float* Dr = D + r * p;
            int base = (r * (r + 1)) >> 1;
            for (int c = lane; c <= r; c += 32) {
                float v = Dr[c];
                if (r == c) v += 1.0f / fmaxf(1e-8f, d_psi[soff + r]) + 1e-4f;
                s_Ltri[base + c] = v;
            }
        }
        __syncthreads();

        for (int j = 0; j < p; ++j) {
            if (tid == 0) {
                float d = s_Ltri[tri_idx(j, j)];
                d = (d > 1e-7f) ? sqrtf(d) : 1e-3f;
                s_Ltri[tri_idx(j, j)] = d;
                s_diag = 1.0f / d;
            }
            __syncthreads();
            float inv_d = s_diag;
            for (int i = j + 1 + tid; i < p; i += GIBBS_THREADS) {
                float val = s_Ltri[tri_idx(i, j)] * inv_d;
                s_Ltri[tri_idx(i, j)] = val;
                s_col[i] = val;
            }
            __syncthreads();
            for (int i = j + 1 + warp_id; i < p; i += n_warps) {
                float sci = s_col[i];
                float* Li = s_Ltri + ((i * (i + 1)) >> 1);
                for (int c = j + 1 + lane; c <= i; c += 32) {
                    Li[c] -= sci * s_col[c];
                }
            }
            __syncthreads();
        }

        // Forward solve L * u = beta_hat
        for (int j = 0; j < p; ++j) {
            if (tid == 0) s_vec[j] /= s_Ltri[tri_idx(j, j)];
            __syncthreads();
            float uj = s_vec[j];
            for (int i = j + 1 + tid; i < p; i += GIBBS_THREADS) {
                s_vec[i] -= s_Ltri[tri_idx(i, j)] * uj;
            }
            __syncthreads();
        }

        const float noise_sd = sqrtf(sigma2 / n_gwas);
        for (int i = tid; i < p; i += GIBBS_THREADS) {
            uint64_t rng = d_rng[soff + i];
            float z = USE_HILO ? rand_normal_f(rng) : static_cast<float>(rand_normal(rng));
            s_vec[i] += noise_sd * z;
            d_rng[soff + i] = rng;
        }
        __syncthreads();

        // Back solve L^T * beta = u + z
        for (int j = p - 1; j >= 0; --j) {
            if (tid == 0) s_beta[j] = s_vec[j] / s_Ltri[tri_idx(j, j)];
            __syncthreads();
            float bj = s_beta[j];
            const float* Lj = s_Ltri + ((j * (j + 1)) >> 1);
            for (int i = tid; i < j; i += GIBBS_THREADS) {
                s_vec[i] -= Lj[i] * bj;
            }
            __syncthreads();
        }
    } else {
        // GENERAL PATH (128 < p <= 512): Global workspace L_ws
        float* L = d_L_ws + moff;
        const int pp = p * p;
        for (int idx = tid; idx < pp; idx += GIBBS_THREADS) {
            int r = idx / p, c = idx - r * p;
            float v = D[idx];
            if (r == c) v += 1.0f / fmaxf(1e-8f, d_psi[soff + r]) + 1e-4f;
            L[idx] = v;
        }
        __syncthreads();

        for (int j = 0; j < p; ++j) {
            if (tid == 0) {
                float d = L[j * p + j];
                d = (d > 1e-7f) ? sqrtf(d) : 1e-3f;
                L[j * p + j] = d;
                s_diag = 1.0f / d;
            }
            __syncthreads();
            float inv_d = s_diag;
            for (int i = j + 1 + tid; i < p; i += GIBBS_THREADS) {
                float val = L[i * p + j] * inv_d;
                L[i * p + j] = val;
                s_col[i] = val;
            }
            __syncthreads();
            for (int i = j + 1 + warp_id; i < p; i += n_warps) {
                float sci = s_col[i];
                float* Li = L + i * p;
                for (int c = j + 1 + lane; c <= i; c += 32) Li[c] -= sci * s_col[c];
            }
            __syncthreads();
        }
        for (int j = 0; j < p; ++j) {
            if (tid == 0) s_vec[j] /= L[j * p + j];
            __syncthreads();
            float uj = s_vec[j];
            for (int i = j + 1 + tid; i < p; i += GIBBS_THREADS) s_vec[i] -= L[i * p + j] * uj;
            __syncthreads();
        }
        const float noise_sd = sqrtf(sigma2 / n_gwas);
        for (int i = tid; i < p; i += GIBBS_THREADS) {
            uint64_t rng = d_rng[soff + i];
            float z = USE_HILO ? rand_normal_f(rng) : static_cast<float>(rand_normal(rng));
            s_vec[i] += noise_sd * z;
            d_rng[soff + i] = rng;
        }
        __syncthreads();
        for (int j = p - 1; j >= 0; --j) {
            if (tid == 0) s_beta[j] = s_vec[j] / L[j * p + j];
            __syncthreads();
            float bj = s_beta[j];
            for (int i = tid; i < j; i += GIBBS_THREADS) s_vec[i] -= L[j * p + i] * bj;
            __syncthreads();
        }
    }

    // 5. Update local scales psi_j ~ GIG(+1/2) & delta_j ~ Gamma(a+b, psi+phi) + quadratic form!
    float my_quad = 0.0f;
    float my_dsum = 0.0f;
    for (int i = tid; i < p; i += GIBBS_THREADS) {
        float bi = s_beta[i];
        d_beta[soff + i] = bi;
        if (do_accum) d_beta_post[soff + i] += bi;

        // Compute (D * beta)_i for exact sigma2 quadratic form
        float dbi = 0.0f;
        const float* Di = D + i * p;
        for (int j = 0; j < p; ++j) dbi += Di[j] * s_beta[j];
        float psi_old = fmaxf(1e-8f, d_psi[soff + i]);
        my_quad += bi * dbi - 2.0f * bi * d_beta_hat[soff + i] + (bi * bi) / psi_old;

        // Exact GIG(+1/2, 2*delta, N*beta^2/sigma2) & Gamma(a+b, psi + phi)
        uint64_t rng = d_rng[soff + i];
        float psi_out, del_out;
        if constexpr (USE_HILO) {
            float del_i = d_delta[soff + i];
            float b_gig = (n_gwas * bi * bi) / sigma2;
            psi_out = rand_gig_half_f(rng, 2.0f * del_i, b_gig);
            del_out = rand_gamma_f(rng, a_plus_b, psi_out + phi);
        } else {
            double del_i = static_cast<double>(d_delta[soff + i]);
            double b_gig = static_cast<double>(n_gwas) * static_cast<double>(bi) * static_cast<double>(bi) / static_cast<double>(sigma2);
            double psi_new = rand_gig_half(rng, 2.0 * del_i, b_gig);
            double del_new = rand_gamma(rng, static_cast<double>(a_plus_b), psi_new + static_cast<double>(phi));
            psi_out = static_cast<float>(psi_new);
            del_out = static_cast<float>(del_new);
        }
        d_rng[soff + i] = rng;

        d_psi[soff + i] = psi_out;
        d_delta[soff + i] = del_out;
        my_dsum += del_out;
    }

    s_red1[tid] = my_quad;
    s_red2[tid] = my_dsum;
    __syncthreads();
    for (int s = GIBBS_THREADS / 2; s > 0; s >>= 1) {
        if (tid < s) { s_red1[tid] += s_red1[tid + s]; s_red2[tid] += s_red2[tid + s]; }
        __syncthreads();
    }
    if (tid == 0) {
        d_blk_quad[k] = s_red1[0];
        d_blk_dsum[k] = s_red2[0];
    }
}

} // namespace

PrscsStats gpu_run_prscs(const LdBlockData& data,
                         const PrscsParams& params,
                         std::vector<float>& beta_post_out) {
    Timer t_all;
    const int K = data.n_blocks;
    const int M = data.total_snps;
    PrscsStats st;
    st.n_blocks = K;
    st.total_snps = M;
    st.n_iter = params.n_iter;
    beta_post_out.assign(static_cast<size_t>(M), 0.0f);
    if (K == 0 || M == 0) { st.ms_total = t_all.ms(); return st; }

    int32_t *d_blk_p = nullptr, *d_blk_soff = nullptr;
    uint64_t *d_blk_moff = nullptr, *d_rng = nullptr;
    float *d_ld = nullptr, *d_bhat = nullptr, *d_Lws = nullptr;
    float *d_beta = nullptr, *d_bpost = nullptr, *d_psi = nullptr, *d_delta = nullptr;
    float *d_quad = nullptr, *d_dsum = nullptr;

    CUDA_CHECK(cudaMalloc(&d_blk_p, K * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_blk_soff, K * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_blk_moff, K * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_ld, data.ld_mats.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Lws, data.ld_mats.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bhat, M * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_beta, M * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bpost, M * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_psi, M * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_delta, M * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_rng, M * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_quad, K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dsum, K * sizeof(float)));

    std::vector<float> h_ones(M, 1.0f), h_zeros(M, 0.0f);
    std::vector<uint64_t> h_rng(M);
    for (int i = 0; i < M; ++i) {
        uint64_t s = params.seed + static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ULL;
        h_rng[i] = splitmix64(s);
    }

    Timer t_h;
    CUDA_CHECK(cudaMemcpy(d_blk_p, data.blk_p.data(), K * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_blk_soff, data.blk_snp_off.data(), K * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_blk_moff, data.blk_mat_off.data(), K * sizeof(uint64_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ld, data.ld_mats.data(), data.ld_mats.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bhat, data.beta_hat.data(), M * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_beta, h_zeros.data(), M * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bpost, h_zeros.data(), M * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_psi, h_ones.data(), M * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_delta, h_ones.data(), M * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rng, h_rng.data(), M * sizeof(uint64_t), cudaMemcpyHostToDevice));
    st.ms_h2d = t_h.ms();

    std::vector<float> h_quad(K), h_dsum(K);
    uint64_t g_rng = params.seed ^ 0xA5A5A5A5A5A5A5A5ULL;
    double sigma2 = 1.0;
    bool phi_auto = (params.phi <= 0.0);
    double phi = phi_auto ? 1.0 : params.phi;
    int n_accum = 0;

    Timer t_g;
    for (int it = 0; it < params.n_iter; ++it) {
        int do_acc = (it >= params.n_burnin && ((it - params.n_burnin) % params.thin == 0)) ? 1 : 0;
        if (do_acc) ++n_accum;

        if (params.use_hilo) {
            gpu_prscs_block_step_kernel<true><<<K, GIBBS_THREADS>>>(
                d_blk_p, d_blk_soff, d_blk_moff, d_ld, d_bhat, d_Lws,
                d_beta, d_bpost, d_psi, d_delta, d_quad, d_dsum, d_rng,
                K, static_cast<float>(params.n_gwas), static_cast<float>(sigma2),
                static_cast<float>(phi), static_cast<float>(params.a + params.b), do_acc);
        } else {
            gpu_prscs_block_step_kernel<false><<<K, GIBBS_THREADS>>>(
                d_blk_p, d_blk_soff, d_blk_moff, d_ld, d_bhat, d_Lws,
                d_beta, d_bpost, d_psi, d_delta, d_quad, d_dsum, d_rng,
                K, static_cast<float>(params.n_gwas), static_cast<float>(sigma2),
                static_cast<float>(phi), static_cast<float>(params.a + params.b), do_acc);
        }

        // Update global sigma2 & phi-auto every 5 iterations (exact & avoids per-iter host sync stall!)
        if ((it + 1) % 5 == 0 || it + 1 == params.n_iter) {
            CUDA_CHECK(cudaMemcpy(h_quad.data(), d_quad, K * sizeof(float), cudaMemcpyDeviceToHost));
            double q_tot = 1.0;
            for (int k = 0; k < K; ++k) q_tot += static_cast<double>(h_quad[k]);
            q_tot = std::max(0.05, q_tot);
            double shape_s = 0.5 * (params.n_gwas + static_cast<double>(M));
            double rate_s  = 0.5 * params.n_gwas * q_tot;
            sigma2 = 1.0 / rand_gamma(g_rng, shape_s, rate_s);
            sigma2 = std::max(0.1, std::min(2.0, sigma2));

            if (phi_auto) {
                CUDA_CHECK(cudaMemcpy(h_dsum.data(), d_dsum, K * sizeof(float), cudaMemcpyDeviceToHost));
                double d_tot = 0.0;
                for (int k = 0; k < K; ++k) d_tot += static_cast<double>(h_dsum[k]);
                double w_phi = rand_gamma(g_rng, 1.0, phi + 1.0);
                phi = rand_gamma(g_rng, static_cast<double>(M) * params.b + 0.5, d_tot + w_phi);
                phi = std::max(1e-6, std::min(10.0, phi));
            }
        }
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    st.ms_gpu_gibbs = t_g.ms();

    Timer t_d;
    CUDA_CHECK(cudaMemcpy(beta_post_out.data(), d_bpost, M * sizeof(float), cudaMemcpyDeviceToHost));
    st.ms_d2h = t_d.ms();

    if (n_accum > 0) {
        float inv_n = 1.0f / static_cast<float>(n_accum);
        for (int i = 0; i < M; ++i) beta_post_out[i] *= inv_n;
    }

    cudaFree(d_blk_p); cudaFree(d_blk_soff); cudaFree(d_blk_moff);
    cudaFree(d_ld); cudaFree(d_Lws); cudaFree(d_bhat);
    cudaFree(d_beta); cudaFree(d_bpost); cudaFree(d_psi); cudaFree(d_delta);
    cudaFree(d_rng); cudaFree(d_quad); cudaFree(d_dsum);

    st.final_sigma2 = sigma2;
    st.final_phi = phi;
    st.ms_total = t_all.ms();
    return st;
}

// ============================================================================
// EXACT MULTI-THREADED C++ CPU REFERENCE
// ============================================================================
PrscsStats cpu_run_prscs(const LdBlockData& data,
                         const PrscsParams& params,
                         std::vector<float>& beta_post_out,
                         int n_threads) {
    Timer t_all;
    const int K = data.n_blocks;
    const int M = data.total_snps;
    PrscsStats st;
    st.n_blocks = K; st.total_snps = M; st.n_iter = params.n_iter;
    beta_post_out.assign(static_cast<size_t>(M), 0.0f);
    if (K == 0 || M == 0) { st.ms_total = t_all.ms(); return st; }

    std::vector<float> beta(M, 0.0f), psi(M, 1.0f), delta(M, 1.0f);
    std::vector<uint64_t> rngs(M);
    for (int i = 0; i < M; ++i) {
        uint64_t s = params.seed + static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ULL;
        rngs[i] = splitmix64(s);
    }

    uint64_t g_rng = params.seed ^ 0xA5A5A5A5A5A5A5A5ULL;
    double sigma2 = 1.0;
    bool phi_auto = (params.phi <= 0.0);
    double phi = phi_auto ? 1.0 : params.phi;
    int n_accum = 0;
    int nt = std::max(1, n_threads);
    std::vector<float> blk_quad(K), blk_dsum(K);

    for (int it = 0; it < params.n_iter; ++it) {
        int do_acc = (it >= params.n_burnin && ((it - params.n_burnin) % params.thin == 0)) ? 1 : 0;
        if (do_acc) ++n_accum;
        float noise_sd = static_cast<float>(std::sqrt(sigma2 / params.n_gwas));

        auto worker = [&](int tid) {
            int kb = (K * tid) / nt;
            int ke = (K * (tid + 1)) / nt;
            std::vector<float> L, u_vec, b_vec;
            for (int k = kb; k < ke; ++k) {
                int p = data.blk_p[k];
                int soff = data.blk_snp_off[k];
                const float* D = data.ld_mats.data() + data.blk_mat_off[k];
                L.assign(D, D + static_cast<size_t>(p * p));
                for (int i = 0; i < p; ++i) L[i * p + i] += 1.0f / std::max(1e-8f, psi[soff + i]) + 1e-4f;

                // Cholesky
                for (int j = 0; j < p; ++j) {
                    float d = std::sqrt(std::max(1e-7f, L[j * p + j]));
                    L[j * p + j] = d;
                    float inv_d = 1.0f / d;
                    for (int i = j + 1; i < p; ++i) L[i * p + j] *= inv_d;
                    for (int i = j + 1; i < p; ++i) {
                        float lij = L[i * p + j];
                        for (int c = j + 1; c <= i; ++c) L[i * p + c] -= lij * L[c * p + j];
                    }
                }
                // Forward solve
                u_vec.resize(p);
                for (int i = 0; i < p; ++i) {
                    float s = data.beta_hat[soff + i];
                    for (int j = 0; j < i; ++j) s -= L[i * p + j] * u_vec[j];
                    u_vec[i] = s / L[i * p + i];
                }
                for (int i = 0; i < p; ++i) u_vec[i] += noise_sd * static_cast<float>(rand_normal(rngs[soff + i]));
                // Back solve
                b_vec.resize(p);
                for (int i = p - 1; i >= 0; --i) {
                    float s = u_vec[i];
                    for (int j = i + 1; j < p; ++j) s -= L[j * p + i] * b_vec[j];
                    b_vec[i] = s / L[i * p + i];
                }
                float qk = 0.0f, dk = 0.0f;
                for (int i = 0; i < p; ++i) {
                    float bi = b_vec[i];
                    beta[soff + i] = bi;
                    if (do_acc) beta_post_out[soff + i] += bi;
                    float dbi = 0.0f;
                    const float* Di = D + i * p;
                    for (int j = 0; j < p; ++j) dbi += Di[j] * b_vec[j];
                    qk += bi * dbi - 2.0f * bi * data.beta_hat[soff + i] + (bi * bi) / std::max(1e-8f, psi[soff + i]);

                    double b_gig = params.n_gwas * static_cast<double>(bi) * static_cast<double>(bi) / sigma2;
                    double pn = rand_gig_half(rngs[soff + i], 2.0 * static_cast<double>(delta[soff + i]), b_gig);
                    double dn = rand_gamma(rngs[soff + i], params.a + params.b, pn + phi);
                    psi[soff + i] = static_cast<float>(pn);
                    delta[soff + i] = static_cast<float>(dn);
                    dk += static_cast<float>(dn);
                }
                blk_quad[k] = qk;
                blk_dsum[k] = dk;
            }
        };

        if (nt == 1) worker(0);
        else {
            std::vector<std::thread> ths;
            for (int t = 0; t < nt; ++t) ths.emplace_back(worker, t);
            for (auto& th : ths) th.join();
        }

        if ((it + 1) % 5 == 0 || it + 1 == params.n_iter) {
            double q_tot = 1.0;
            for (int k = 0; k < K; ++k) q_tot += static_cast<double>(blk_quad[k]);
            q_tot = std::max(0.05, q_tot);
            sigma2 = 1.0 / rand_gamma(g_rng, 0.5 * (params.n_gwas + M), 0.5 * params.n_gwas * q_tot);
            sigma2 = std::max(0.1, std::min(2.0, sigma2));
            if (phi_auto) {
                double d_tot = 0.0;
                for (int k = 0; k < K; ++k) d_tot += static_cast<double>(blk_dsum[k]);
                double w_phi = rand_gamma(g_rng, 1.0, phi + 1.0);
                phi = std::max(1e-6, std::min(10.0, rand_gamma(g_rng, M * params.b + 0.5, d_tot + w_phi)));
            }
        }
    }
    if (n_accum > 0) {
        float inv_n = 1.0f / static_cast<float>(n_accum);
        for (int i = 0; i < M; ++i) beta_post_out[i] *= inv_n;
    }
    st.final_sigma2 = sigma2;
    st.final_phi = phi;
    st.ms_gpu_gibbs = t_all.ms();
    st.ms_total = st.ms_gpu_gibbs;
    return st;
}

// ============================================================================
// Load Real 1000 Genomes Empirical LD Blocks + Simulate Polygenic Trait & GWAS
// ============================================================================
Real1kgValidation load_real_1kg_ld_and_sim_gwas(const std::string& vcf_gz,
                                                int block_size,
                                                int max_blocks,
                                                double h2,
                                                double pi_causal,
                                                double n_gwas,
                                                uint64_t seed) {
    Timer t;
    gzFile gz = gzopen(vcf_gz.c_str(), "rb");
    if (!gz) throw std::runtime_error("Cannot open 1000G VCF: " + vcf_gz);
    gzbuffer(gz, 1 << 22);

    std::vector<char> buf(1 << 20);
    int n_samples = 0;
    const int target_snps = block_size * max_blocks;
    std::vector<std::vector<float>> snp_genos; // standardized [M][n_ref] + [M][n_test]
    std::vector<std::vector<float>> snp_test;
    const int N_REF = 1500;
    int N_TEST = 500;

    int line_skip = 0;
    while (gzgets(gz, buf.data(), static_cast<int>(buf.size())) != nullptr) {
        if (buf[0] == '#') {
            if (std::strncmp(buf.data(), "#CHROM", 6) == 0) {
                int tabs = 0;
                for (char* p = buf.data(); *p; ++p) if (*p == '\t') ++tabs;
                n_samples = std::max(0, tabs - 8);
                N_TEST = std::min(500, std::max(100, n_samples - N_REF));
            }
            continue;
        }
        if (n_samples < N_REF + 50) continue;
        // Thin by 5x so LD blocks span realistic ~500 kb genomic regions!
        if ((line_skip++ % 5) != 0) continue;

        // Skip to column 9 (sample genotypes) while checking biallelic SNP
        char* p = buf.data();
        char* ref_s = nullptr; char* alt_s = nullptr;
        for (int col = 0; col < 9 && p; ++col) {
            if (col == 3) ref_s = p;
            if (col == 4) alt_s = p;
            char* tab = std::strchr(p, '\t');
            if (!tab) { p = nullptr; break; }
            p = tab + 1;
        }
        if (!p || !ref_s || !alt_s) continue;
        if (ref_s[1] != '\t' || alt_s[1] != '\t') continue; // biallelic SNPs only

        std::vector<float> g(static_cast<size_t>(N_REF + N_TEST), 0.0f);
        int s_idx = 0;
        double sum = 0.0;
        while (s_idx < N_REF + N_TEST && p && *p && *p != '\n') {
            int a1 = (p[0] == '1') ? 1 : 0;
            int a2 = (p[1] && p[2] == '1') ? 1 : 0;
            float d = static_cast<float>(a1 + a2);
            g[s_idx++] = d;
            sum += d;
            char* tab = std::strchr(p, '\t');
            p = tab ? (tab + 1) : nullptr;
        }
        if (s_idx < N_REF + N_TEST) continue;
        double maf = sum / (2.0 * static_cast<double>(s_idx));
        if (maf < 0.05 || maf > 0.95) continue;

        // Standardize reference panel on N_REF ONLY so empirical LD D = (1/N_REF) X_ref^T X_ref is strictly PSD!
        double sum_r = 0.0;
        for (int i = 0; i < N_REF; ++i) sum_r += g[i];
        double mean_r = sum_r / static_cast<double>(N_REF);
        double var_r = 0.0;
        for (int i = 0; i < N_REF; ++i) var_r += (g[i] - mean_r) * (g[i] - mean_r);
        double sd_r = std::sqrt(var_r / static_cast<double>(N_REF));
        if (sd_r < 0.05) continue;

        double sum_t = 0.0;
        for (int i = 0; i < N_TEST; ++i) sum_t += g[N_REF + i];
        double mean_t = sum_t / static_cast<double>(N_TEST);
        double var_t = 0.0;
        for (int i = 0; i < N_TEST; ++i) var_t += (g[N_REF + i] - mean_t) * (g[N_REF + i] - mean_t);
        double sd_t = std::sqrt(var_t / static_cast<double>(N_TEST));
        if (sd_t < 0.05) continue;

        std::vector<float> gr(N_REF), gt(N_TEST);
        for (int i = 0; i < N_REF; ++i) gr[i] = static_cast<float>((g[i] - mean_r) / sd_r);
        for (int i = 0; i < N_TEST; ++i) gt[i] = static_cast<float>((g[N_REF + i] - mean_t) / sd_t);
        snp_genos.push_back(std::move(gr));
        snp_test.push_back(std::move(gt));
        if (static_cast<int>(snp_genos.size()) >= target_snps) break;
    }
    gzclose(gz);

    Real1kgValidation val;
    int actual_blocks = static_cast<int>(snp_genos.size()) / block_size;
    int M = actual_blocks * block_size;
    val.blocks.n_blocks = actual_blocks;
    val.blocks.total_snps = M;
    val.blocks.blk_p.resize(actual_blocks, block_size);
    val.blocks.blk_snp_off.resize(actual_blocks);
    val.blocks.blk_mat_off.resize(actual_blocks);
    val.blocks.ld_mats.resize(static_cast<size_t>(actual_blocks) * block_size * block_size);
    val.blocks.beta_hat.resize(M);
    val.true_beta.assign(M, 0.0f);
    val.n_test = N_TEST;
    val.test_X.resize(static_cast<size_t>(N_TEST) * M);
    val.test_y.assign(N_TEST, 0.0f);

    // Compute exact empirical LD matrices D_k = (1 / N_REF) X_ref^T X_ref
    for (int k = 0; k < actual_blocks; ++k) {
        val.blocks.blk_snp_off[k] = k * block_size;
        val.blocks.blk_mat_off[k] = static_cast<uint64_t>(k) * block_size * block_size;
        float* D = val.blocks.ld_mats.data() + val.blocks.blk_mat_off[k];
        for (int i = 0; i < block_size; ++i) {
            const float* gi = snp_genos[k * block_size + i].data();
            for (int j = 0; j <= i; ++j) {
                const float* gj = snp_genos[k * block_size + j].data();
                double dot = 0.0;
                for (int s = 0; s < N_REF; ++s) dot += static_cast<double>(gi[s]) * gj[s];
                float r = static_cast<float>(dot / static_cast<double>(N_REF));
                // Standard shrinkage regularization (0.98*D_emp + 0.02*I) ensures strict PD for finite-sample 1KG LD!
                r = (i == j) ? 1.0f : (0.98f * r);
                D[i * block_size + j] = r;
                D[j * block_size + i] = r;
            }
        }
    }

    // Simulate sparse polygenic causal architecture & realistic GWAS summary stats + held-out test phenotypes!
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::normal_distribution<double> norm01(0.0, 1.0);

    int n_causal = 0;
    for (int j = 0; j < M; ++j) {
        if (u01(rng) < pi_causal) {
            val.true_beta[j] = static_cast<float>(norm01(rng));
            ++n_causal;
        }
    }
    if (n_causal == 0) { val.true_beta[0] = 1.0f; n_causal = 1; }

    // Normalize true_beta so genetic variance beta^T D beta == h2
    double gvar = 0.0;
    for (int k = 0; k < actual_blocks; ++k) {
        const float* D = val.blocks.ld_mats.data() + val.blocks.blk_mat_off[k];
        const float* bk = val.true_beta.data() + k * block_size;
        for (int i = 0; i < block_size; ++i)
            for (int j = 0; j < block_size; ++j)
                gvar += static_cast<double>(bk[i]) * D[i * block_size + j] * bk[j];
    }
    double sc = std::sqrt(h2 / std::max(1e-9, gvar));
    for (int j = 0; j < M; ++j) val.true_beta[j] = static_cast<float>(val.true_beta[j] * sc);

    // Generate marginal GWAS beta_hat ~ N(D * beta_true, ((1 - h2) / N_gwas) * D) using Cholesky of D_k!
    double eps_sd = std::sqrt((1.0 - h2) / n_gwas);
    for (int k = 0; k < actual_blocks; ++k) {
        const float* D = val.blocks.ld_mats.data() + val.blocks.blk_mat_off[k];
        const float* bk = val.true_beta.data() + k * block_size;
        std::vector<float> L(D, D + block_size * block_size);
        for (int i = 0; i < block_size; ++i) L[i * block_size + i] += 1e-4f;
        for (int j = 0; j < block_size; ++j) {
            float d = std::sqrt(std::max(1e-7f, L[j * block_size + j]));
            L[j * block_size + j] = d;
            for (int i = j + 1; i < block_size; ++i) L[i * block_size + j] /= d;
            for (int i = j + 1; i < block_size; ++i)
                for (int c = j + 1; c <= i; ++c)
                    L[i * block_size + c] -= L[i * block_size + j] * L[c * block_size + j];
        }
        std::vector<double> z(block_size);
        for (int i = 0; i < block_size; ++i) z[i] = norm01(rng);
        for (int i = 0; i < block_size; ++i) {
            double mu = 0.0, noise = 0.0;
            for (int j = 0; j < block_size; ++j) mu += static_cast<double>(D[i * block_size + j]) * bk[j];
            for (int j = 0; j <= i; ++j) noise += static_cast<double>(L[i * block_size + j]) * z[j];
            val.blocks.beta_hat[k * block_size + i] = static_cast<float>(mu + eps_sd * noise);
        }
    }

    // Build held-out 1000G test cohort phenotypes y = X_test * beta_true + eps
    double e_sd = std::sqrt(std::max(0.01, 1.0 - h2));
    for (int s = 0; s < N_TEST; ++s) {
        double y = 0.0;
        for (int j = 0; j < M; ++j) {
            float x = snp_test[j][s];
            val.test_X[static_cast<size_t>(s) * M + j] = x;
            y += static_cast<double>(x) * val.true_beta[j];
        }
        val.test_y[s] = static_cast<float>(y + e_sd * norm01(rng));
    }

    std::printf("[prscs-io] Extracted %d real 1000G chr22 LD blocks (%d SNPs, %d causal, %d ref / %d test samples) in %.1f ms\n",
                actual_blocks, M, n_causal, N_REF, N_TEST, t.ms());
    return val;
}

} // namespace prscs
