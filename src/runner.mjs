/**
 * Multi-seed, multi-budget benchmark runner + non-monotonicity probe.
 */

import { performance } from 'node:perf_hooks';
import { SparseMoEModel } from './moe_model.mjs';
import {
  uniformAllocator,
  localMseAllocator,
  attentionEntropyAllocator,
  kvsteerAllocator,
} from './allocators.mjs';
import { meanBits } from './quant.mjs';

/**
 * Probe configuration-dependence / non-monotonicity:
 * For each layer l, test upgrading l from 2->4 bits under two different
 * background configurations (A: all others 4-bit; B: alternating 2/6-bit).
 * Count how many layers exhibit sign-flipped KL impact (helps in one config,
 * hurts in another) due to downstream MoE router interactions.
 */
export function probeNonMonotonicity(model, batch, refOutputs) {
  const L = model.numLayers;
  const baseA = new Array(L).fill(4);
  const baseB = Array.from({ length: L }, (_, i) => (i % 2 === 0 ? 2 : 6));

  let signFlips = 0;
  const examples = [];

  for (let l = 0; l < L; l++) {
    const cfgA_lo = baseA.slice();
    const cfgA_hi = baseA.slice();
    cfgA_lo[l] = 2;
    cfgA_hi[l] = 4;

    const cfgB_lo = baseB.slice();
    const cfgB_hi = baseB.slice();
    cfgB_lo[l] = 2;
    cfgB_hi[l] = 4;

    const klA_lo = model.evaluateBatch(batch, cfgA_lo, refOutputs).meanKl;
    const klA_hi = model.evaluateBatch(batch, cfgA_hi, refOutputs).meanKl;
    const deltaA = klA_hi - klA_lo; // negative = improvement

    const klB_lo = model.evaluateBatch(batch, cfgB_lo, refOutputs).meanKl;
    const klB_hi = model.evaluateBatch(batch, cfgB_hi, refOutputs).meanKl;
    const deltaB = klB_hi - klB_lo;

    if ((deltaA < -1e-6 && deltaB > 1e-6) || (deltaA > 1e-6 && deltaB < -1e-6)) {
      signFlips += 1;
      examples.push({ layer: l, deltaA, deltaB });
    }
  }

  return {
    layersTested: L,
    signFlips,
    examples,
  };
}

export function runBenchmark(options = {}) {
  const numLayers = options.layers ?? 8;
  const numExperts = options.experts ?? 8;
  const topK = options.topK ?? 2;
  const seqLen = options.seqLen ?? 48;
  const dModel = options.dModel ?? 32;
  const numHeads = options.numHeads ?? 4;
  const batchSize = options.batchSize ?? 6;
  const seeds = options.seeds ?? [42, 137, 2026];
  const budgets = options.budgets ?? [3, 4, 5];

  const perSeedResults = [];

  for (const seed of seeds) {
    const model = new SparseMoEModel({
      numLayers,
      dModel,
      numHeads,
      numExperts,
      topK,
      seqLen,
      seed,
    });
    const batch = model.sampleBatch(batchSize, 1001);
    const fp32Config = new Array(numLayers).fill(32);
    const refRun = model.evaluateBatch(batch, fp32Config, null);
    const refOutputs = refRun.outputs;

    const nonMono = probeNonMonotonicity(model, batch, refOutputs);
    const budgetResults = {};

    for (const budget of budgets) {
      // 1. Uniform
      const uCfg = uniformAllocator(numLayers, budget);
      const uEval = model.evaluateBatch(batch, uCfg, refOutputs);

      // 2. Local MSE Greedy
      const lCfg = localMseAllocator(model, batch, budget);
      const lEval = model.evaluateBatch(batch, lCfg, refOutputs);

      // 3. Attention-Entropy Weighted Greedy
      const eCfg = attentionEntropyAllocator(model, batch, budget, refOutputs);
      const eEval = model.evaluateBatch(batch, eCfg, refOutputs);

      // 4. KVSteer (with shared-prefix reuse + certified elimination)
      const t0 = performance.now();
      const kRes = kvsteerAllocator(model, batch, budget, refOutputs, {
        usePrefixReuse: true,
        useElimination: true,
      });
      const kvsteerMs = performance.now() - t0;

      // 5. KVSteer naive ablation (no prefix reuse, no elimination) for speedup measurement
      const t1 = performance.now();
      const kNaive = kvsteerAllocator(model, batch, budget, refOutputs, {
        usePrefixReuse: false,
        useElimination: false,
      });
      const naiveMs = performance.now() - t1;

      budgetResults[budget] = {
        uniform: {
          config: uCfg,
          avgBits: meanBits(uCfg),
          meanKl: uEval.meanKl,
          top1Acc: uEval.top1Acc,
          routerFlipRate: uEval.routerFlipRate,
          meanLocalMse: uEval.meanLocalMse,
        },
        local_mse: {
          config: lCfg,
          avgBits: meanBits(lCfg),
          meanKl: lEval.meanKl,
          top1Acc: lEval.top1Acc,
          routerFlipRate: lEval.routerFlipRate,
          meanLocalMse: lEval.meanLocalMse,
        },
        attn_entropy: {
          config: eCfg,
          avgBits: meanBits(eCfg),
          meanKl: eEval.meanKl,
          top1Acc: eEval.top1Acc,
          routerFlipRate: eEval.routerFlipRate,
          meanLocalMse: eEval.meanLocalMse,
        },
        kvsteer: {
          config: kRes.config,
          avgBits: meanBits(kRes.config),
          meanKl: kRes.evalResult.meanKl,
          top1Acc: kRes.evalResult.top1Acc,
          routerFlipRate: kRes.evalResult.routerFlipRate,
          meanLocalMse: kRes.evalResult.meanLocalMse,
          searchStats: kRes.searchStats,
          wallMs: kvsteerMs,
          naiveWallMs: naiveMs,
          layerEvalSpeedup:
            kRes.searchStats.layerEvals > 0
              ? kNaive.searchStats.layerEvals / kRes.searchStats.layerEvals
              : 1,
          wallSpeedup: kvsteerMs > 0 ? naiveMs / kvsteerMs : 1,
        },
      };
    }

    perSeedResults.push({ seed, nonMono, budgets: budgetResults });
  }

  // Aggregate across seeds
  const summary = {};
  const methods = ['uniform', 'local_mse', 'attn_entropy', 'kvsteer'];
  for (const budget of budgets) {
    summary[budget] = {};
    for (const m of methods) {
      const kls = perSeedResults.map((r) => r.budgets[budget][m].meanKl);
      const accs = perSeedResults.map((r) => r.budgets[budget][m].top1Acc);
      const flips = perSeedResults.map((r) => r.budgets[budget][m].routerFlipRate);
      const avg = (arr) => arr.reduce((a, b) => a + b, 0) / arr.length;

      const entry = {
        meanKl: avg(kls),
        top1Acc: avg(accs),
        routerFlipRate: avg(flips),
      };
      if (m === 'kvsteer') {
        entry.layerEvalSpeedup = avg(
          perSeedResults.map((r) => r.budgets[budget].kvsteer.layerEvalSpeedup)
        );
        entry.wallSpeedup = avg(
          perSeedResults.map((r) => r.budgets[budget].kvsteer.wallSpeedup)
        );
      }
      summary[budget][m] = entry;
    }
    const localKl = summary[budget].local_mse.meanKl;
    const kvKl = summary[budget].kvsteer.meanKl;
    summary[budget].klReductionVsLocalPct =
      localKl > 1e-12 ? ((localKl - kvKl) / localKl) * 100 : 0;
  }

  const totalSignFlips = perSeedResults.reduce((a, r) => a + r.nonMono.signFlips, 0);
  const totalLayersTested = perSeedResults.reduce((a, r) => a + r.nonMono.layersTested, 0);

  return {
    meta: {
      benchmark: 'kvsteer-bench',
      version: '0.1.0',
      referencePaper: 'arXiv:2612.40477v1',
      nodeVersion: process.version,
      config: { numLayers, numExperts, topK, seqLen, dModel, numHeads, batchSize, seeds, budgets },
    },
    nonMonotonicity: {
      totalSignFlips,
      totalLayersTested,
      signFlipRate: totalLayersTested > 0 ? totalSignFlips / totalLayersTested : 0,
    },
    summary,
    perSeedResults,
  };
}
