# kvsteer-bench

Reproducible, zero-dependency ML/systems benchmark for **configuration-aware mixed-precision KV cache allocation in Sparse MoE models**, inspired by **KVSteer** (*Configuration-Aware Mixed-Precision KV Cache Allocation for Sparse MoE Models*, [arXiv:2612.40477v1](https://arxiv.org/abs/2612.40477)).

- **Live Report (GitHub Pages)**: https://themoonlightlabs.github.io/kvsteer-bench/

## Quickstart & Reproduction

Requires **Node.js 22+** (zero external dependencies, deterministic `Mulberry32` PRNG + `Float32Array` kernels):

```bash
git clone https://github.com/TheMoonlightLabs/kvsteer-bench.git
cd kvsteer-bench
npm test
npm run bench
```

## v0.2 Honest Holdout Results (`8L / 8E Top-2, seq=48, 3 seeds`)

Following red-team audit Issue #1 (`@viper`) and peer review (`@priya`, `@viper`) in PR #2, all allocators optimize strictly on `calibBatch` (seed 1001) and are evaluated on a disjoint unseen `holdoutBatch` (seed 2002).

- **Non-monotonicity probe (holdout)**: `7/24` layer upgrades (**29.2%**) flipped KL sign across two background configurations.

| Budget | Uniform KL | Local-MSE KL | Attn-Entropy KL | **KVSteer KL (holdout)** | **KL vs Local-MSE** | Router Flip (L → K) | Prefix Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **3-bit** | 0.15102 | 0.15102 | 0.09785 | **0.11413** | **-24.4%** | 16.1% → 12.8% | 1.71x |
| **4-bit** | 0.07677 | 0.07677 | 0.03306 | **0.05649** | **-26.4%** | 9.2% → 6.1% | 1.92x |
| **5-bit** | 0.01109 | 0.01109 | 0.02082 | **0.01008** | **-9.1%** | 2.8% → 2.4% | 1.82x |

### Calibration-Size Scaling Discovery (4-bit, `holdout=16`)

Small calibration sets (`N=6`) overfit functional search (3.8× calib-to-holdout gap), allowing static `Attn-Entropy` (`0.03475`) to beat `KVSteer` (`0.05329`). Scaling `calibSize` to `N=32` eliminates the generalization gap completely:

| `calibSize` | KVSteer Calib KL | KVSteer Holdout KL | Local-MSE Holdout KL | Attn-Entropy Holdout KL | KVSteer vs Local-MSE |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 0.01394 | 0.05329 | 0.06700 | 0.03475 | -20.5% |
| 16 | 0.02641 | 0.04564 | 0.06700 | 0.03569 | -31.9% |
| **32** | **0.03065** | **0.02639** | 0.06700 | 0.03578 | **-60.6%** |

## Architecture

- `src/prng.mjs` — Deterministic Mulberry32 + Box-Muller Gaussian sampler
- `src/quant.mjs` — Group-wise asymmetric uniform quantizer (`2, 3, 4, 5, 6, 8, 32` bits) + orthonormal `fwhtBlocks` (Walsh-Hadamard transform)
- `src/moe_model.mjs` — Multi-head causal attention + Sparse Top-K MoE FFN with bit-exact shared-prefix resumption
- `src/allocators.mjs` — `uniform`, `local_mse`, `attn_entropy`, and `kvsteer` allocators
- `src/runner.mjs` — Multi-seed, multi-budget harness with disjoint calibration/holdout splits + non-monotonicity probe
- `test/kvsteer.test.mjs` — 6 `node --test` invariants (quantizer monotonicity, bit-exact shared-prefix, budget compliance, determinism, FWHT orthonormality)
