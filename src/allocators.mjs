/**
 * Mixed-precision KV cache bitwidth allocators under a fixed average bit budget.
 *
 * Allowed quantized bitwidths: [2, 3, 4, 6, 8]
 *
 * Strategies:
 *  1. uniformAllocator           - constant bitwidth closest to budget
 *  2. localMseAllocator          - greedy by local KV reconstruction MSE reduction per bit
 *  3. attentionEntropyAllocator  - greedy by (local KV MSE * attention sharpness) per bit
 *  4. kvsteerAllocator           - configuration-aware functional swap search with
 *                                  shared-prefix reuse & certified candidate elimination
 */

export const QUANT_LEVELS = [2, 3, 4, 5, 6, 8];

function nextLevelUp(b) {
  const idx = QUANT_LEVELS.indexOf(b);
  return idx >= 0 && idx < QUANT_LEVELS.length - 1 ? QUANT_LEVELS[idx + 1] : null;
}

function nextLevelDown(b) {
  const idx = QUANT_LEVELS.indexOf(b);
  return idx > 0 ? QUANT_LEVELS[idx - 1] : null;
}

/**
 * Build a valid uniform-ish baseline config whose total bits <= targetTotalBits.
 */
export function uniformAllocator(numLayers, avgBudget) {
  const targetTotal = Math.round(numLayers * avgBudget);
  // Pick highest QUANT_LEVEL <= avgBudget
  let base = QUANT_LEVELS[0];
  for (const lvl of QUANT_LEVELS) {
    if (lvl <= avgBudget) base = lvl;
  }
  const config = new Array(numLayers).fill(base);
  let total = base * numLayers;
  // Fill remaining budget deterministically from layer 0
  let i = 0;
  while (i < numLayers) {
    const up = nextLevelUp(config[i]);
    if (up !== null && total + (up - config[i]) <= targetTotal) {
      total += up - config[i];
      config[i] = up;
    }
    i++;
  }
  return config;
}

/**
 * Static greedy allocator: starts all layers at 2-bit and upgrades layers
 * with the largest local score reduction per bit until budget is exhausted.
 */
function greedyLocalAllocator(model, batch, avgBudget, weightFn) {
  const L = model.numLayers;
  const targetTotal = Math.round(L * avgBudget);
  const config = new Array(L).fill(QUANT_LEVELS[0]);
  let total = QUANT_LEVELS[0] * L;

  // Precompute per-layer weights from FP32 reference if needed
  const weights = weightFn ? weightFn(model, batch) : new Float32Array(L).fill(1);

  while (true) {
    let bestLayer = -1;
    let bestGainPerBit = -1;
    let bestUp = null;

    for (let l = 0; l < L; l++) {
      const up = nextLevelUp(config[l]);
      if (up === null) continue;
      const cost = up - config[l];
      if (total + cost > targetTotal) continue;

      const curMse = model.getQuantizedKV(l, config[l]).mse;
      const nextMse = model.getQuantizedKV(l, up).mse;
      const gainPerBit = (weights[l] * (curMse - nextMse)) / cost;
      if (gainPerBit > bestGainPerBit) {
        bestGainPerBit = gainPerBit;
        bestLayer = l;
        bestUp = up;
      }
    }

    if (bestLayer === -1) break;
    total += bestUp - config[bestLayer];
    config[bestLayer] = bestUp;
  }

  return config;
}

export function localMseAllocator(model, batch, avgBudget) {
  return greedyLocalAllocator(model, batch, avgBudget, null);
}

export function attentionEntropyAllocator(model, batch, avgBudget, refOutputs) {
  return greedyLocalAllocator(model, batch, avgBudget, () => {
    const L = model.numLayers;
    const maxEnt = Math.log(model.seqLen);
    const weights = new Float32Array(L);
    for (let l = 0; l < L; l++) {
      let entSum = 0;
      for (let b = 0; b < refOutputs.length; b++) {
        entSum += refOutputs[b].attnEntropies[l];
      }
      const meanEnt = entSum / refOutputs.length;
      // Sharper (lower entropy) attention layers get higher weight
      weights[l] = Math.max(0.1, maxEnt - meanEnt);
    }
    return weights;
  });
}

/**
 * KVSteer-inspired configuration-aware functional swap search.
 *
 * Key mechanisms from arXiv:2612.40477:
 *  1. Functional feedback: evaluates candidate precision swaps (up layer i, down layer j)
 *     using actual end-to-end KL divergence against FP32 reference.
 *  2. Shared-prefix reuse: when swapping (i, j), starts forward pass from min(i, j)
 *     using cached hidden states of the current configuration.
 *  3. Certified candidate elimination: tracks per-layer single-step marginal KL impact;
 *     prunes swap pairs (i, j) that previously worsened KL beyond a certified margin.
 */
export function kvsteerAllocator(model, batch, avgBudget, refOutputs, opts = {}) {
  const maxRounds = opts.maxRounds ?? 6;
  const usePrefixReuse = opts.usePrefixReuse ?? true;
  const useElimination = opts.useElimination ?? true;

  const L = model.numLayers;
  const config = localMseAllocator(model, batch, avgBudget);

  model.resetStats();
  let currentEval = model.evaluateBatch(batch, config, refOutputs, 0, null);
  let bestKl = currentEval.meanKl;

  // Track certified-bad directional moves: key `${i}->${up}|${j}->${down}` -> worst delta
  const eliminated = new Set();
  let swapsEvaluated = 0;
  let swapsPruned = 0;
  let swapsAccepted = 0;

  for (let round = 0; round < maxRounds; round++) {
    let bestSwap = null;
    let bestSwapEval = null;
    let bestSwapKl = bestKl;

    for (let i = 0; i < L; i++) {
      const up = nextLevelUp(config[i]);
      if (up === null) continue;
      const gainCost = up - config[i];

      for (let j = 0; j < L; j++) {
        if (i === j) continue;
        const down = nextLevelDown(config[j]);
        if (down === null) continue;
        const saveCost = config[j] - down;
        if (gainCost !== saveCost) continue; // preserve exact total bit budget

        const moveKey = `${i}:${config[i]}->${up}|${j}:${config[j]}->${down}`;
        if (useElimination && eliminated.has(moveKey)) {
          swapsPruned += 1;
          continue;
        }

        const cand = config.slice();
        cand[i] = up;
        cand[j] = down;

        const startLayer = usePrefixReuse ? Math.min(i, j) : 0;
        const candEval = model.evaluateBatch(
          batch,
          cand,
          refOutputs,
          startLayer,
          usePrefixReuse ? currentEval.outputs : null
        );
        swapsEvaluated += 1;

        if (candEval.meanKl < bestSwapKl - 1e-7) {
          bestSwapKl = candEval.meanKl;
          bestSwap = { i, j, up, down, cand };
          bestSwapEval = candEval;
        } else if (useElimination && candEval.meanKl > bestKl * 1.15 + 1e-4) {
          // Certify this swap as strongly harmful in current neighborhood
          eliminated.add(moveKey);
        }
      }
    }

    if (!bestSwap) break;

    config[bestSwap.i] = bestSwap.up;
    config[bestSwap.j] = bestSwap.down;
    currentEval = bestSwapEval;
    bestKl = bestSwapKl;
    swapsAccepted += 1;
  }

  return {
    config,
    evalResult: currentEval,
    searchStats: {
      layerEvals: model.layerEvalCount,
      swapsEvaluated,
      swapsPruned,
      swapsAccepted,
    },
  };
}
