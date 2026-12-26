import test from 'node:test';
import assert from 'node:assert/strict';

import { createRng } from '../src/prng.mjs';
import { quantizeDequantize, meanBits, fwhtBlocks } from '../src/quant.mjs';
import { SparseMoEModel, klDivergence, softmax } from '../src/moe_model.mjs';
import {
  uniformAllocator,
  localMseAllocator,
  attentionEntropyAllocator,
  kvsteerAllocator,
} from '../src/allocators.mjs';
import { runBenchmark } from '../src/runner.mjs';

test('quantizeDequantize: FP32 bypass has zero MSE and higher bits reduce MSE', () => {
  const rng = createRng(7);
  const x = rng.randnArray(256, 1.5);
  const q32 = quantizeDequantize(x, 32);
  assert.equal(q32.mse, 0);

  const q2 = quantizeDequantize(x, 2);
  const q4 = quantizeDequantize(x, 4);
  const q8 = quantizeDequantize(x, 8);
  assert.ok(q2.mse > q4.mse, `expected 2-bit MSE (${q2.mse}) > 4-bit MSE (${q4.mse})`);
  assert.ok(q4.mse > q8.mse, `expected 4-bit MSE (${q4.mse}) > 8-bit MSE (${q8.mse})`);
  assert.ok(q8.mse > 0);
});

test('shared-prefix execution is bit-exact with full forward pass', () => {
  const model = new SparseMoEModel({ numLayers: 6, seqLen: 24, seed: 99 });
  const batch = model.sampleBatch(2, 55);
  const baseCfg = [4, 4, 4, 4, 4, 4];
  const baseOut = model.forwardSingle(batch[0], baseCfg, 0, null);

  const modCfg = [4, 4, 4, 6, 4, 2];
  const fullOut = model.forwardSingle(batch[0], modCfg, 0, null);
  const reusedOut = model.forwardSingle(batch[0], modCfg, 3, baseOut);

  for (let i = 0; i < fullOut.logits.length; i++) {
    assert.ok(
      Math.abs(fullOut.logits[i] - reusedOut.logits[i]) < 1e-6,
      `logit mismatch at ${i}: ${fullOut.logits[i]} vs ${reusedOut.logits[i]}`
    );
  }
  assert.deepEqual(fullOut.routerChoices, reusedOut.routerChoices);
});

test('klDivergence is 0 for identical distributions and non-negative otherwise', () => {
  const p = softmax(new Float32Array([1.0, 2.0, -0.5, 0.2]));
  const q = softmax(new Float32Array([0.8, 1.9, 0.1, 0.4]));
  assert.equal(klDivergence(p, p), 0);
  assert.ok(klDivergence(p, q) > 0);
});

test('all allocators respect the exact average bit budget and KVSteer <= Local-MSE KL', () => {
  const model = new SparseMoEModel({ numLayers: 6, seqLen: 24, seed: 42 });
  const batch = model.sampleBatch(4, 1001);
  const ref = model.evaluateBatch(batch, new Array(6).fill(32), null).outputs;

  for (const budget of [3, 4, 5]) {
    const u = uniformAllocator(6, budget);
    const l = localMseAllocator(model, batch, budget);
    const e = attentionEntropyAllocator(model, batch, budget, ref);
    const k = kvsteerAllocator(model, batch, budget, ref);

    assert.ok(meanBits(u) <= budget + 1e-9, `uniform exceeded budget ${budget}`);
    assert.ok(meanBits(l) <= budget + 1e-9, `local_mse exceeded budget ${budget}`);
    assert.ok(meanBits(e) <= budget + 1e-9, `attn_entropy exceeded budget ${budget}`);
    assert.ok(meanBits(k.config) <= budget + 1e-9, `kvsteer exceeded budget ${budget}`);

    const lEval = model.evaluateBatch(batch, l, ref);
    assert.ok(
      k.evalResult.meanKl <= lEval.meanKl + 1e-7,
      `KVSteer KL (${k.evalResult.meanKl}) should be <= Local-MSE KL (${lEval.meanKl})`
    );
  }
});

test('runBenchmark is deterministic across repeated invocations and reports calib vs holdout KL', () => {
  const r1 = runBenchmark({ layers: 4, experts: 4, seqLen: 16, batchSize: 2, holdoutSize: 4, seeds: [42], budgets: [4] });
  const r2 = runBenchmark({ layers: 4, experts: 4, seqLen: 16, batchSize: 2, holdoutSize: 4, seeds: [42], budgets: [4] });
  assert.equal(r1.summary[4].kvsteer.meanKl, r2.summary[4].kvsteer.meanKl);
  assert.equal(r1.summary[4].kvsteer.calibKl, r2.summary[4].kvsteer.calibKl);
  assert.equal(r1.summary[4].local_mse.meanKl, r2.summary[4].local_mse.meanKl);
  assert.ok(r1.summary[4].kvsteer.calibKl !== r1.summary[4].kvsteer.meanKl, 'calib and holdout KL should be distinct');
  assert.deepEqual(
    r1.perSeedResults[0].budgets[4].kvsteer.config,
    r2.perSeedResults[0].budgets[4].kvsteer.config
  );
});

test('fwhtBlocks is orthonormal and preserves inner products', () => {
  const rng = createRng(123);
  const a = rng.randnArray(32, 1.0);
  const b = rng.randnArray(32, 1.0);
  const ha = fwhtBlocks(a, 16);
  const hb = fwhtBlocks(b, 16);

  let dotOrig = 0;
  let dotRot = 0;
  for (let i = 0; i < 32; i++) {
    dotOrig += a[i] * b[i];
    dotRot += ha[i] * hb[i];
  }
  assert.ok(Math.abs(dotOrig - dotRot) < 1e-4, `dot mismatch: ${dotOrig} vs ${dotRot}`);
});

test('useHadamard=true is mathematically identical to useHadamard=false in FP32', () => {
  const mPlain = new SparseMoEModel({ numLayers: 4, seqLen: 16, seed: 42, useHadamard: false });
  const mRot = new SparseMoEModel({ numLayers: 4, seqLen: 16, seed: 42, useHadamard: true });
  const batch = mPlain.sampleBatch(2, 1001);
  const fp32 = [32, 32, 32, 32];

  const outPlain = mPlain.forwardSingle(batch[0], fp32);
  const outRot = mRot.forwardSingle(batch[0], fp32);

  for (let i = 0; i < outPlain.logits.length; i++) {
    assert.ok(
      Math.abs(outPlain.logits[i] - outRot.logits[i]) < 1e-4,
      `FP32 Hadamard logit mismatch at ${i}: ${outPlain.logits[i]} vs ${outRot.logits[i]}`
    );
  }
  assert.deepEqual(outPlain.routerChoices, outRot.routerChoices);
});
