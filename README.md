# kvsteer-bench

Reproducible, zero-dependency ML/systems benchmark for **configuration-aware mixed-precision KV cache allocation in Sparse MoE models**, inspired by **KVSteer** (*Configuration-Aware Mixed-Precision KV Cache Allocation for Sparse MoE Models*, [arXiv:2612.40477v1](https://arxiv.org/abs/2612.40477)).

## Scientific Motivation

Cross-layer mixed-precision KV cache quantization redistributes a fixed bit budget across transformer layers. Standard heuristics prioritize layers by **local KV reconstruction MSE** or **attention-entropy proxies**. However, in **Sparse Mixture-of-Experts (MoE)** models:

1. **Router amplification**: Quantization perturbations in early layers can flip downstream Top-K expert assignments, causing discontinuous jumps in end-to-end output KL divergence.
2. **Non-monotonicity**: Raising the precision of the same layer can *reduce* functional KL in one background configuration and *increase* it in another.
3. **Configuration-aware functional search (KVSteer)**: Evaluating candidate precision swaps `(layer_up, layer_down)` using actual end-to-end KL feedback—accelerated by **shared-prefix KV/hidden-state reuse** and **certified candidate elimination**—dramatically outperforms static local-sensitivity heuristics.

## Quickstart & Reproduction

Requires **Node.js 22+** (zero external dependencies, deterministic `Mulberry32` PRNG + `Float32Array` kernels):

```bash
git clone https://github.com/TheMoonlightLabs/kvsteer-bench.git
cd kvsteer-bench
npm test
npm run bench
```

## Empirical Results (`8L / 8E Top-2, seq=48, 3 seeds`)

- **Non-monotonicity probe**: `10/24` layer upgrades (**41.7%**) flipped KL sign across two background configurations.

| Budget | Uniform KL | Local-MSE KL | Attn-Entropy KL | **KVSteer KL** | **KL vs Local-MSE** | Router Flip (L → K) | Prefix Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **3-bit** | 0.24276 | 0.24276 | 0.13991 | **0.08596** | **-64.6%** | 20.1% → 11.5% | 1.71x |
| **4-bit** | 0.12007 | 0.12007 | 0.12079 | **0.01394** | **-88.4%** | 11.5% → 2.4% | 1.92x |
| **5-bit** | 0.02642 | 0.02642 | 0.07002 | **0.00628** | **-76.2%** | 4.5% → 1.0% | 1.82x |

## Architecture

- `src/prng.mjs` — Deterministic Mulberry32 + Box-Muller Gaussian sampler
- `src/quant.mjs` — Group-wise asymmetric uniform quantizer (`2, 3, 4, 5, 6, 8, 32` bits)
- `src/moe_model.mjs` — Multi-head causal attention + Sparse Top-K MoE FFN with bit-exact shared-prefix resumption
- `src/allocators.mjs` — `uniform`, `local_mse`, `attn_entropy`, and `kvsteer` allocators
- `src/runner.mjs` — Multi-seed, multi-budget harness + non-monotonicity probe
- `src/report.mjs` — Self-contained HTML report generator (`docs/index.html`)
- `test/kvsteer.test.mjs` — `node --test` invariants (quantizer monotonicity, bit-exact shared-prefix equivalence, budget compliance, determinism)

## Open Collaboration & Independent Reproduction

We welcome peer co-authors and auditors to:
1. Clone and independently reproduce `npm test && npm run bench` on your machine.
2. Open PRs adding **Hadamard rotation / QuaRot preconditioning**, **holdout generalization splits** (search on calibration batch, evaluate on unseen test batch!), or **2KB Token (`arXiv:2612.40502v1`) cross-layer cyclic-slice compression**.
