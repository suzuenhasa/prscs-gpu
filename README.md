> [!WARNING]
> **Experimental GPU Acceleration Demo — Not a Source of Truth**
>
> This repository is a **research prototype and proof-of-concept demonstrating GPU/CUDA speedup potential**. It has **not** been formally validated for clinical, diagnostic, operational, or production scientific use — please **do not** use it as a sole source of truth or for medical, clinical, or mission-critical decisions.
>
> I'd love to explore **independent validation, edge-case testing, and comparisons against reference CPU pipelines** — if you're a domain expert or researcher interested in verifying or extending these results, please open an issue or PR!

# prscs-gpu

**Zero-dependency CUDA C++17 Bayesian Continuous-Shrinkage Polygenic Risk Score (`PRS-CS` / `PRS-CS-auto`) Gibbs Sampler.**

`prscs-gpu` implements the exact Ge et al. (*Nature Communications* 2019) hierarchical continuous-shrinkage Bayesian Gibbs sampler natively in CUDA — with **zero external math libraries** (no `cuSOLVER`, no `cuBLAS`, no `cuRAND`, no Python/NumPy) — running **1,703 genome-wide Berisa-Pickrell LD blocks × 1,000 Gibbs iterations (1.70 million 128×128 Cholesky-Gibbs factorizations) in 12.1 seconds** on an RTX 2070 (**39.5× faster** than 1-core C++ `-O3`, **12.4× faster** than 8-core C++ `-O3`, **~150×+ faster** than Python `PRScs.py`).

![prscs-gpu Benchmark and Real 1000 Genomes chr22 Validation](results/prscs_gpu_benchmark.png)

---

## Real 1000 Genomes Phase 3 `chr22` Validation (Held-Out `N = 500`, `h² = 0.50`, 2% Causal)

| Method (64 Empirical 1000G LD Blocks, 8,192 SNPs, 1,000 Gibbs Iters) | Held-Out Test $R^2$ | Gain vs. GWAS | GPU-vs-CPU Posterior $r$ |
|---|---:|---:|---:|
| Marginal GWAS (no LD adjustment) | 0.3691 | 1.00× | — |
| Thresholded P+T (`\|z\| ≥ 2.5`) | 0.3713 | 1.01× | — |
| **`prscs-gpu` (`PRS-CS-auto` GPU)** | **0.5435** | **1.47× (98.3% of Oracle!)** | **`0.999910`** |
| `PRS-CS-auto` (8-Core C++ CPU Ref.) | 0.5437 | 1.47× | Reference |
| Oracle (True $\boldsymbol{\beta}$) | 0.5528 | — | — |

## Genome-Wide Throughput (1,703 LD Blocks × 128 SNPs = 217,984 SNPs × 1,000 Gibbs Iters)

| Implementation (1.703M Cholesky-Gibbs Updates, RTX 2070 vs. 8-Core CPU) | Wall Time | Throughput | Speedup |
|---|---:|---:|---:|
| **`prscs-gpu` (100% SMEM Packed Cholesky Kernel)** | **12.07 s** | **141,110 block-steps/s** | **12.4× vs 8T / 39.5× vs 1T** |
| **`prscs-gpu` (GPU + PCIe Total)** | **12.11 s** | **140,630 block-steps/s** | **12.4× vs 8T / 39.3× vs 1T** |
| C++ `-O3` Reference (8 CPU threads) | 150.1 s (`2.5 min`) | 11,346 block-steps/s | 1.0× (8T) |
| C++ `-O3` Reference (1 CPU thread) | 476.1 s (`7.9 min`) | 3,577 block-steps/s | 1.0× (1T) |

---

## Architecture

1. **100% On-Chip Shared-Memory Packed Lower-Triangular Cholesky**: For $p \le 128$, the packed lower triangle ($8,256$ floats = `32.25 KB`) resides completely in shared memory with warp-per-row coalesced updates (`8 warps / CTA`, zero global writes during the entire Cholesky + forward solve + back solve!).
2. **Exact Closed-Form $\text{GIG}(+\frac{1}{2})$ Local Scale Sampler**: For the PRS-CS default $a = 1$, $a - \frac{1}{2} = +\frac{1}{2}$ transforms exactly via $Y = 1/X \sim \text{InverseGaussian}(\sqrt{2\delta / b_{\text{gig}}}, 2\delta)$ — sampled in O(1) via Michael-Schucany-Haas with zero rejection loops and zero warp divergence!
3. **Full `PRS-CS-auto` Hierarchical Updates**: Jointly samples $\boldsymbol{\beta}_k$, local scales $\psi_j$, auxiliary scales $\delta_j \sim \text{Gamma}(a+b, \psi_j + \phi)$, residual variance $\sigma^2$, and global shrinkage $\phi$.

---

## Build & Usage

```bash
make -j4

# Validate on real 1000 Genomes Phase 3 chr22 empirical LD blocks + held-out cohort
./prscs-gpu validate --vcf chr22_1kg_phase3.vcf.gz --blocks 64 --block-size 128

# Genome-wide 1,703 LD-block benchmark vs 1T & 8T CPU C++
./prscs-gpu bench --blocks 1703 --block-size 128 --iters 1000
./prscs-gpu bench --blocks 1703 --block-size 128 --iters 1000 --precision hilo  # Pure FP32 RNG (0 .f64 PTX ops, ~10% faster on RTX)
```

## License

MIT License — see [LICENSE](LICENSE).
