/**
 * Deterministic Sparse MoE Transformer decode simulator in Float32Array.
 * Models:
 *  - L transformer layers, each with:
 *      - Multi-head attention attending to a cached prefix of length seqLen
 *      - Per-layer KV cache quantization (2, 3, 4, 6, 8, or 32 bits)
 *      - Top-K Sparse MoE FFN with router gate logits & distinct expert projections
 *  - Shared-prefix execution: resume forward pass from `startLayer` using cached
 *    intermediate hidden states from a previous configuration.
 */

import { createRng } from './prng.mjs';
import { quantizeDequantize } from './quant.mjs';

function rmsNorm(x) {
  const n = x.length;
  let ss = 0;
  for (let i = 0; i < n; i++) ss += x[i] * x[i];
  const inv = 1 / Math.sqrt(ss / n + 1e-6);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = x[i] * inv;
  return out;
}

function matVec(mat, vec, rows, cols) {
  const out = new Float32Array(rows);
  for (let r = 0; r < rows; r++) {
    let sum = 0;
    const offset = r * cols;
    for (let c = 0; c < cols; c++) {
      sum += mat[offset + c] * vec[c];
    }
    out[r] = sum;
  }
  return out;
}

export function softmax(logits) {
  const n = logits.length;
  let maxVal = -Infinity;
  for (let i = 0; i < n; i++) {
    if (logits[i] > maxVal) maxVal = logits[i];
  }
  const out = new Float32Array(n);
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const e = Math.exp(logits[i] - maxVal);
    out[i] = e;
    sum += e;
  }
  const inv = 1 / (sum + 1e-12);
  for (let i = 0; i < n; i++) out[i] *= inv;
  return out;
}

export function klDivergence(pRef, pCand) {
  let kl = 0;
  const eps = 1e-12;
  for (let i = 0; i < pRef.length; i++) {
    const p = pRef[i];
    if (p > eps) {
      const q = Math.max(pCand[i], eps);
      kl += p * Math.log(p / q);
    }
  }
  return Math.max(0, kl);
}

export function topKIndices(arr, k) {
  const idx = Array.from({ length: arr.length }, (_, i) => i);
  idx.sort((a, b) => arr[b] - arr[a]);
  return idx.slice(0, k);
}

function silu(x) {
  return x / (1 + Math.exp(-x));
}

export class SparseMoEModel {
  /**
   * @param {object} cfg
   * @param {number} cfg.numLayers
   * @param {number} cfg.dModel
   * @param {number} cfg.numHeads
   * @param {number} cfg.numExperts
   * @param {number} cfg.topK
   * @param {number} cfg.vocabSize
   * @param {number} cfg.seqLen
   * @param {number} cfg.groupSize
   * @param {number} cfg.seed
   */
  constructor(cfg = {}) {
    this.numLayers = cfg.numLayers ?? 8;
    this.dModel = cfg.dModel ?? 32;
    this.numHeads = cfg.numHeads ?? 4;
    this.dHead = this.dModel / this.numHeads;
    if (!Number.isInteger(this.dHead)) {
      throw new Error(`dModel (${this.dModel}) must be divisible by numHeads (${this.numHeads})`);
    }
    this.numExperts = cfg.numExperts ?? 8;
    this.topK = cfg.topK ?? 2;
    this.dHidden = cfg.dHidden ?? this.dModel * 2;
    this.vocabSize = cfg.vocabSize ?? 64;
    this.seqLen = cfg.seqLen ?? 48;
    this.groupSize = cfg.groupSize ?? 16;
    this.seed = cfg.seed ?? 42;

    const rng = createRng(this.seed);
    const scale = 1 / Math.sqrt(this.dModel);
    const ffnScale = 1 / Math.sqrt(this.dHidden);

    this.layers = [];
    for (let l = 0; l < this.numLayers; l++) {
      // Heterogeneous layer outlier/scale structure (mimicking real LLMs where
      // early/middle layers can have higher KV variance or tighter router margins).
      const kvScale = l === 0 || l === this.numLayers - 1 ? 1.45 : 0.9 + 0.25 * ((l % 3) / 2);
      const routerTemp = l % 2 === 1 ? 2.4 : 1.5; // sharper routing in odd layers

      const wQ = rng.randnArray(this.dModel * this.dModel, scale);
      const wO = rng.randnArray(this.dModel * this.dModel, scale);
      const wRouter = rng.randnArray(this.numExperts * this.dModel, scale * routerTemp);

      const experts = [];
      for (let e = 0; e < this.numExperts; e++) {
        experts.push({
          wUp: rng.randnArray(this.dHidden * this.dModel, scale * 1.2),
          wDown: rng.randnArray(this.dModel * this.dHidden, ffnScale * 1.2),
        });
      }

      // Pre-populated prefix KV cache [seqLen * dModel]
      const kCache = rng.randnArray(this.seqLen * this.dModel, kvScale);
      const vCache = rng.randnArray(this.seqLen * this.dModel, kvScale);

      // Inject realistic attention sink / heavy-hitter outlier in token 0
      for (let d = 0; d < this.dModel; d++) {
        kCache[d] *= 2.8;
        vCache[d] *= 1.8;
      }

      this.layers.push({
        index: l,
        wQ,
        wO,
        wRouter,
        experts,
        kCache,
        vCache,
        quantCache: new Map(), // bitwidth -> { kDeq, vDeq, mse }
      });
    }

    this.lmHead = rng.randnArray(this.vocabSize * this.dModel, scale * 1.3);
    this.layerEvalCount = 0;
  }

  resetStats() {
    this.layerEvalCount = 0;
  }

  /**
   * Retrieve (or compute and cache) quantized K/V tensors for a layer at `bits`.
   */
  getQuantizedKV(layerIdx, bits) {
    const layer = this.layers[layerIdx];
    if (layer.quantCache.has(bits)) {
      return layer.quantCache.get(bits);
    }
    const qK = quantizeDequantize(layer.kCache, bits, this.groupSize);
    const qV = quantizeDequantize(layer.vCache, bits, this.groupSize);
    const entry = {
      kDeq: qK.dequant,
      vDeq: qV.dequant,
      mse: 0.5 * (qK.mse + qV.mse),
    };
    layer.quantCache.set(bits, entry);
    return entry;
  }

  /**
   * Generate a deterministic batch of decode query hidden states.
   */
  sampleBatch(batchSize = 4, batchSeed = 1001) {
    const rng = createRng(this.seed * 31 + batchSeed);
    const batch = [];
    for (let b = 0; b < batchSize; b++) {
      batch.push(rng.randnArray(this.dModel, 1.0));
    }
    return batch;
  }

  /**
   * Run a single decode step through the Sparse MoE Transformer.
   * If `prefix` is provided ({ hiddenBeforeLayer, routerChoices, attnEntropies, localMses })
   * and `startLayer > 0`, reuses layers `0..startLayer-1` with zero recomputation.
   */
  forwardSingle(inputHidden, bitConfig, startLayer = 0, prefix = null) {
    if (bitConfig.length !== this.numLayers) {
      throw new Error(`bitConfig length (${bitConfig.length}) !== numLayers (${this.numLayers})`);
    }

    const hiddenBeforeLayer = new Array(this.numLayers + 1);
    const routerChoices = new Array(this.numLayers);
    const attnEntropies = new Float32Array(this.numLayers);
    const localMses = new Float32Array(this.numLayers);

    let h;
    if (startLayer > 0 && prefix) {
      for (let l = 0; l < startLayer; l++) {
        hiddenBeforeLayer[l] = prefix.hiddenBeforeLayer[l];
        routerChoices[l] = prefix.routerChoices[l];
        attnEntropies[l] = prefix.attnEntropies[l];
        localMses[l] = prefix.localMses[l];
      }
      h = prefix.hiddenBeforeLayer[startLayer];
      hiddenBeforeLayer[startLayer] = h;
    } else {
      startLayer = 0;
      h = inputHidden;
      hiddenBeforeLayer[0] = h;
    }

    const invSqrtD = 1 / Math.sqrt(this.dHead);

    for (let l = startLayer; l < this.numLayers; l++) {
      this.layerEvalCount += 1;
      const layer = this.layers[l];
      const bits = bitConfig[l];
      const { kDeq, vDeq, mse } = this.getQuantizedKV(l, bits);
      localMses[l] = mse;

      // 1. Multi-head attention over quantized KV prefix
      const hNorm = rmsNorm(h);
      const q = matVec(layer.wQ, hNorm, this.dModel, this.dModel);
      const attnOut = new Float32Array(this.dModel);
      let entropySum = 0;

      for (let head = 0; head < this.numHeads; head++) {
        const hOff = head * this.dHead;
        const scores = new Float32Array(this.seqLen);
        for (let t = 0; t < this.seqLen; t++) {
          let dot = 0;
          const kBase = t * this.dModel + hOff;
          for (let d = 0; d < this.dHead; d++) {
            dot += q[hOff + d] * kDeq[kBase + d];
          }
          scores[t] = dot * invSqrtD;
        }
        const probs = softmax(scores);
        for (let t = 0; t < this.seqLen; t++) {
          const p = probs[t];
          if (p > 1e-12) entropySum -= p * Math.log(p);
        }
        for (let t = 0; t < this.seqLen; t++) {
          const p = probs[t];
          const vBase = t * this.dModel + hOff;
          for (let d = 0; d < this.dHead; d++) {
            attnOut[hOff + d] += p * vDeq[vBase + d];
          }
        }
      }
      attnEntropies[l] = entropySum / this.numHeads;

      const proj = matVec(layer.wO, attnOut, this.dModel, this.dModel);
      const hMid = new Float32Array(this.dModel);
      for (let i = 0; i < this.dModel; i++) hMid[i] = h[i] + proj[i];

      // 2. Sparse Top-K MoE FFN
      const hMidNorm = rmsNorm(hMid);
      const routerLogits = matVec(layer.wRouter, hMidNorm, this.numExperts, this.dModel);
      const chosen = topKIndices(routerLogits, this.topK);
      routerChoices[l] = chosen;

      const chosenLogits = new Float32Array(this.topK);
      for (let k = 0; k < this.topK; k++) chosenLogits[k] = routerLogits[chosen[k]];
      const gateWeights = softmax(chosenLogits);

      const moeOut = new Float32Array(this.dModel);
      for (let k = 0; k < this.topK; k++) {
        const exp = layer.experts[chosen[k]];
        const gw = gateWeights[k];
        const up = matVec(exp.wUp, hMidNorm, this.dHidden, this.dModel);
        for (let j = 0; j < this.dHidden; j++) up[j] = silu(up[j]);
        const down = matVec(exp.wDown, up, this.dModel, this.dHidden);
        for (let i = 0; i < this.dModel; i++) moeOut[i] += gw * down[i];
      }

      const hNext = new Float32Array(this.dModel);
      for (let i = 0; i < this.dModel; i++) hNext[i] = hMid[i] + moeOut[i];
      h = hNext;
      hiddenBeforeLayer[l + 1] = h;
    }

    const finalNorm = rmsNorm(h);
    const logits = matVec(this.lmHead, finalNorm, this.vocabSize, this.dModel);
    const probs = softmax(logits);
    let top1 = 0;
    for (let i = 1; i < probs.length; i++) {
      if (probs[i] > probs[top1]) top1 = i;
    }

    return {
      logits,
      probs,
      top1,
      hiddenBeforeLayer,
      routerChoices,
      attnEntropies,
      localMses,
    };
  }

  /**
   * Evaluate a bitwidth configuration over a batch against FP32 reference outputs.
   */
  evaluateBatch(batch, bitConfig, refOutputs, startLayer = 0, prefixBatch = null) {
    let klSum = 0;
    let top1Match = 0;
    let routerFlips = 0;
    let routerTotal = 0;
    let mseSum = 0;
    const outputs = new Array(batch.length);

    for (let b = 0; b < batch.length; b++) {
      const prefix = prefixBatch ? prefixBatch[b] : null;
      const out = this.forwardSingle(batch[b], bitConfig, startLayer, prefix);
      outputs[b] = out;

      if (refOutputs) {
        const ref = refOutputs[b];
        klSum += klDivergence(ref.probs, out.probs);
        if (out.top1 === ref.top1) top1Match += 1;
        for (let l = 0; l < this.numLayers; l++) {
          const rSet = ref.routerChoices[l];
          const cSet = out.routerChoices[l];
          routerTotal += this.topK;
          for (let k = 0; k < this.topK; k++) {
            if (!rSet.includes(cSet[k])) routerFlips += 1;
          }
        }
      }
      for (let l = 0; l < this.numLayers; l++) mseSum += out.localMses[l];
    }

    return {
      meanKl: refOutputs ? klSum / batch.length : 0,
      top1Acc: refOutputs ? top1Match / batch.length : 1,
      routerFlipRate: routerTotal > 0 ? routerFlips / routerTotal : 0,
      meanLocalMse: mseSum / (batch.length * this.numLayers),
      outputs,
    };
  }
}
