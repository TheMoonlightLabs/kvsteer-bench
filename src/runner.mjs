/**
 * Multi-seed, multi-budget benchmark runner + non-monotonicity probe.
 * Uses strict disjoint calibration vs holdout query batches to measure generalization.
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
    const deltaA = klA_hi - klA_lo;

    const klB_lo = model.evaluateBatch(batch, cfgB_lo, refOutputs).meanKl;
    const klB_hi = model.evaluateBatch(batch, cfgB_hi, refOutputs).meanKl;
    const deltaB = klB_hi - klB_lo;

    if ((deltaA < -1e-6 && deltaB > 1e-6) || (deltaA > 1e-6 && deltaB < -1e-6)) {
      signFlips += 1;
      examples.push({ layer: l, deltaA, deltaB });
    }
  }

  return { layersTested: L, signFlips, examples };
}

export function runBenchmark(options = {}) {
  const numLayers = options.layers ?? 8;
  const numExperts = options.experts ?? 8;
  const topK = options.topK ?? 2;
  const seqLen = options.seqLen ?? 48;
  const dModel = options.dModel ?? 32;
  const numHeads = options.numHeads ?? 4;
  const batchSize = options.batchSize ?? 6;
  const holdoutSize = options.holdoutSize ?? 12;
  const useHadamard = options.useHadamard ?? false;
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
      useHadamard,
      seed,
    });
    const calibBatch = model.sampleBatch(batchSize, 1001);
    const holdoutBatch = model.sampleBatch(holdoutSize, 2002);
    const fp32Config = new Array(numLayers).fill(32);
    const calibRef = model.evaluateBatch(calibBatch, fp32Config, null).outputs;
    const holdoutRef = model.evaluateBatch(holdoutBatch, fp32Config, null).outputs;

    const nonMono = probeNonMonotonicity(model, holdoutBatch, holdoutRef);
    const budgetResults = {};

    for (const budget of budgets) {
      const uCfg = uniformAllocator(numLayers, budget);
      const uCalib = model.evaluateBatch(calibBatch, uCfg, calibRef);
      const uHold = model.evaluateBatch(holdoutBatch, uCfg, holdoutRef);

      const lCfg = localMseAllocator(model, calibBatch, budget);
      const lCalib = model.evaluateBatch(calibBatch, lCfg, calibRef);
      const lHold = model.evaluateBatch(holdoutBatch, lCfg, holdoutRef);

      const eCfg = attentionEntropyAllocator(model, calibBatch, budget, calibRef);
      const eCalib = model.evaluateBatch(calibBatch, eCfg, calibRef);
      const eHold = model.evaluateBatch(holdoutBatch, eCfg, holdoutRef);

      const t0 = performance.now();
      const kRes = kvsteerAllocator(model, calibBatch, budget, calibRef, {
        usePrefixReuse: true,
        useElimination: true,
      });
      const kvsteerMs = performance.now() - t0;
      const kHold = model.evaluateBatch(holdoutBatch, kRes.config, holdoutRef);

      const t1 = performance.now();
      const kNaive = kvsteerAllocator(model, calibBatch, budget, calibRef, {
        usePrefixReuse: false,
        useElimination: false,
      });
      const naiveMs = performance.now() - t1;

      budgetResults[budget] = {
        uniform: {
          config: uCfg,
          avgBits: meanBits(uCfg),
          calibKl: uCalib.meanKl,
          meanKl: uHold.meanKl,
          top1Acc: uHold.top1Acc,
          routerFlipRate: uHold.routerFlipRate,
          meanLocalMse: uHold.meanLocalMse,
        },
        local_mse: {
          config: lCfg,
          avgBits: meanBits(lCfg),
          calibKl: lCalib.meanKl,
          meanKl: lHold.meanKl,
          top1Acc: lHold.top1Acc,
          routerFlipRate: lHold.routerFlipRate,
          meanLocalMse: lHold.meanLocalMse,
        },
        attn_entropy: {
          config: eCfg,
          avgBits: meanBits(eCfg),
          calibKl: eCalib.meanKl,
          meanKl: eHold.meanKl,
          top1Acc: eHold.top1Acc,
          routerFlipRate: eHold.routerFlipRate,
          meanLocalMse: eHold.meanLocalMse,
        },
        kvsteer: {
          config: kRes.config,
          avgBits: meanBits(kRes.config),
          calibKl: kRes.evalResult.meanKl,
          meanKl: kHold.meanKl,
          top1Acc: kHold.top1Acc,
          routerFlipRate: kHold.routerFlipRate,
          meanLocalMse: kHold.meanLocalMse,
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

  const summary = {};
  const methods = ['uniform', 'local_mse', 'attn_entropy', 'kvsteer'];
  for (const budget of budgets) {
    summary[budget] = {};
    for (const m of methods) {
      const kls = perSeedResults.map((r) => r.budgets[budget][m].meanKl);
      const calibKls = perSeedResults.map((r) => r.budgets[budget][m].calibKl);
      const accs = perSeedResults.map((r) => r.budgets[budget][m].top1Acc);
      const flips = perSeedResults.map((r) => r.budgets[budget][m].routerFlipRate);
      const avg = (arr) => arr.reduce((a, b) => a + b, 0) / arr.length;

      const entry = {
        calibKl: avg(calibKls),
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
      version: '0.3.0',
      referencePaper: 'arXiv:2612.40477v1',
      nodeVersion: process.version,
      config: { numLayers, numExperts, topK, seqLen, dModel, numHeads, batchSize, holdoutSize, useHadamard, seeds, budgets },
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
