#!/usr/bin/env node
/**
 * CLI for kvsteer-bench.
 */

import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname } from 'node:path';
import { runBenchmark } from './runner.mjs';
import { generateHtmlReport } from './report.mjs';

function parseArgs(argv) {
  const opts = {};
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--layers') opts.layers = Number(argv[++i]);
    else if (a === '--experts') opts.experts = Number(argv[++i]);
    else if (a === '--top-k') opts.topK = Number(argv[++i]);
    else if (a === '--seq') opts.seqLen = Number(argv[++i]);
    else if (a === '--d-model') opts.dModel = Number(argv[++i]);
    else if (a === '--heads') opts.numHeads = Number(argv[++i]);
    else if (a === '--batch') opts.batchSize = Number(argv[++i]);
    else if (a === '--holdout') opts.holdoutSize = Number(argv[++i]);
    else if (a === '--hadamard') opts.useHadamard = true;
    else if (a === '--seeds') {
      const val = argv[++i];
      if (val.includes(',')) {
        opts.seeds = val.split(',').map(Number);
      } else {
        const count = Number(val);
        opts.seeds = Array.from({ length: count }, (_, idx) => 42 + idx * 95);
      }
    } else if (a === '--budgets') {
      opts.budgets = argv[++i].split(',').map(Number);
    } else if (a === '--out') opts.out = argv[++i];
    else if (a === '--html') opts.html = argv[++i];
    else if (a === '--help' || a === '-h') {
      console.log(`Usage: node src/cli.mjs [options]
  --layers N       Number of transformer layers (default: 8)
  --experts N      Number of MoE experts per layer (default: 8)
  --top-k N        Active experts per token (default: 2)
  --seq N          Cached prefix length (default: 48)
  --batch N        Calibration batch size (default: 6)
  --holdout N      Disjoint holdout batch size (default: 12)
  --hadamard       Enable QuaRot Hadamard (FWHT) Q/K rotation
  --seeds N|a,b,c  Number of seeds or comma-separated list (default: 42,137,2026)
  --budgets a,b,c  Average bit budgets (default: 3,4,5)
  --out PATH       Write full JSON results
  --html PATH      Write static HTML report`);
      process.exit(0);
    }
  }
  return opts;
}

const opts = parseArgs(process.argv.slice(2));
const report = runBenchmark(opts);

console.log('\n=== kvsteer-bench (arXiv:2612.40477v1) ===');
console.log(
  `Config: ${report.meta.config.numLayers}L, ${report.meta.config.numExperts}E (Top-${report.meta.config.topK}), seq=${report.meta.config.seqLen}, hadamard=${report.meta.config.useHadamard}, seeds=[${report.meta.config.seeds.join(',')}]`
);
console.log(
  `Non-monotonicity probe: ${report.nonMonotonicity.totalSignFlips}/${report.nonMonotonicity.totalLayersTested} layer upgrades (${(report.nonMonotonicity.signFlipRate * 100).toFixed(1)}%) flipped KL sign across background configs.\n`
);

console.log(
  'Budget | Uniform KL | Local-MSE KL | Attn-Ent KL | KVSteer KL | vs Local | Router Flip (L->K) | Prefix Speedup'
);
console.log(
  '-------+------------+--------------+-------------+------------+----------+--------------------+---------------'
);
for (const b of report.meta.config.budgets) {
  const s = report.summary[b];
  console.log(
    `${String(b + '-bit').padEnd(6)} | ` +
      `${s.uniform.meanKl.toFixed(5).padEnd(10)} | ` +
      `${s.local_mse.meanKl.toFixed(5).padEnd(12)} | ` +
      `${s.attn_entropy.meanKl.toFixed(5).padEnd(11)} | ` +
      `${s.kvsteer.meanKl.toFixed(5).padEnd(10)} | ` +
      `${('-' + s.klReductionVsLocalPct.toFixed(1) + '%').padEnd(8)} | ` +
      `${((s.local_mse.routerFlipRate * 100).toFixed(1) + '% -> ' + (s.kvsteer.routerFlipRate * 100).toFixed(1) + '%').padEnd(18)} | ` +
      `${s.kvsteer.layerEvalSpeedup.toFixed(2)}x`
  );
}

if (opts.out) {
  mkdirSync(dirname(opts.out), { recursive: true });
  writeFileSync(opts.out, JSON.stringify(report, null, 2) + '\n');
  console.log(`\nWrote JSON report -> ${opts.out}`);
}

if (opts.html) {
  mkdirSync(dirname(opts.html), { recursive: true });
  writeFileSync(opts.html, generateHtmlReport(report));
  console.log(`Wrote HTML report -> ${opts.html}`);
}
