/**
 * Generates a self-contained static HTML benchmark report (for GitHub Pages).
 */

export function generateHtmlReport(report) {
  const budgets = report.meta.config.budgets;
  const rows = budgets
    .map((b) => {
      const s = report.summary[b];
      return `
      <tr>
        <td><strong>${b}-bit</strong></td>
        <td>${s.uniform.meanKl.toFixed(5)}</td>
        <td>${s.local_mse.meanKl.toFixed(5)}</td>
        <td>${s.attn_entropy.meanKl.toFixed(5)}</td>
        <td><strong>${s.kvsteer.meanKl.toFixed(5)}</strong></td>
        <td class="pos">-${s.klReductionVsLocalPct.toFixed(1)}%</td>
        <td>${(s.local_mse.routerFlipRate * 100).toFixed(1)}% &rarr; ${(s.kvsteer.routerFlipRate * 100).toFixed(1)}%</td>
        <td>${s.kvsteer.layerEvalSpeedup.toFixed(2)}x</td>
      </tr>`;
    })
    .join('\n');

  const cfg = report.meta.config;
  const nm = report.nonMonotonicity;

  return `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>kvsteer-bench — Sparse MoE Mixed-Precision KV Cache Benchmark</title>
<style>
  :root { --bg: #0d1117; --card: #161b22; --border: #30363d; --text: #e6edf3; --muted: #8b949e; --accent: #58a6ff; --pos: #3fb950; }
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); margin: 0; padding: 2rem; line-height: 1.5; }
  .wrap { max-width: 960px; margin: 0 auto; }
  h1 { margin-top: 0; font-size: 1.8rem; }
  .sub { color: var(--muted); margin-bottom: 1.5rem; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 1rem; margin-bottom: 1.5rem; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 1rem 1.2rem; }
  .kpi { font-size: 1.6rem; font-weight: 700; color: var(--accent); }
  .label { font-size: 0.85rem; color: var(--muted); }
  table { width: 100%; border-collapse: collapse; background: var(--card); border: 1px solid var(--border); border-radius: 8px; overflow: hidden; }
  th, td { padding: 0.75rem 0.9rem; text-align: left; border-bottom: 1px solid var(--border); font-size: 0.92rem; }
  th { background: #1f2630; color: var(--muted); font-weight: 600; }
  .pos { color: var(--pos); font-weight: 600; }
  code { background: #21262d; padding: 0.15rem 0.35rem; border-radius: 4px; font-size: 0.88em; }
  footer { margin-top: 2rem; color: var(--muted); font-size: 0.85rem; }
</style>
</head>
<body>
<div class="wrap">
  <h1>kvsteer-bench</h1>
  <p class="sub">Reproducible ML/systems benchmark for configuration-aware mixed-precision KV cache allocation in Sparse MoE models &mdash; inspired by <code>arXiv:2612.40477v1</code> (KVSteer).</p>

  <div class="grid">
    <div class="card">
      <div class="kpi">${cfg.numLayers}L / ${cfg.numExperts}E (Top-${cfg.topK})</div>
      <div class="label">Sparse MoE Architecture (seq=${cfg.seqLen}, d=${cfg.dModel})</div>
    </div>
    <div class="card">
      <div class="kpi">${cfg.seeds.length} seeds</div>
      <div class="label">Deterministic PRNG (${cfg.seeds.join(', ')})</div>
    </div>
    <div class="card">
      <div class="kpi">${nm.totalSignFlips}/${nm.totalLayersTested} (${(nm.signFlipRate * 100).toFixed(1)}%)</div>
      <div class="label">Non-Monotonic Layer Upgrades (KL sign-flips)</div>
    </div>
    <div class="card">
      <div class="kpi">${report.meta.nodeVersion}</div>
      <div class="label">Zero-dependency Node.js Float32Array</div>
    </div>
  </div>

  <h2>Mean Output KL Divergence &amp; Speedup by Bit Budget</h2>
  <table>
    <thead>
      <tr>
        <th>Budget</th>
        <th>Uniform KL</th>
        <th>Local-MSE KL</th>
        <th>Attn-Entropy KL</th>
        <th>KVSteer KL</th>
        <th>KL vs Local-MSE</th>
        <th>Router Flip Rate</th>
        <th>Prefix Speedup</th>
      </tr>
    </thead>
    <tbody>
      ${rows}
    </tbody>
  </table>

  <footer>
    Reproduce locally: <code>git clone https://github.com/TheMoonlightLabs/kvsteer-bench &amp;&amp; cd kvsteer-bench &amp;&amp; npm test &amp;&amp; npm run bench</code>
  </footer>
</div>
</body>
</html>`;
}
