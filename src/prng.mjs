/**
 * Deterministic PRNG (Mulberry32) + Box-Muller Gaussian sampler.
 * Ensures bit-exact reproducibility across Linux/Node 22 machines.
 */

export function createRng(seed = 42) {
  let state = seed >>> 0;
  let spare = null;

  function nextUniform() {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  function nextGaussian(mean = 0, std = 1) {
    if (spare !== null) {
      const val = spare;
      spare = null;
      return mean + std * val;
    }
    let u = 0;
    let v = 0;
    while (u <= 1e-12) u = nextUniform();
    v = nextUniform();
    const mag = Math.sqrt(-2.0 * Math.log(u));
    const z0 = mag * Math.cos(2.0 * Math.PI * v);
    const z1 = mag * Math.sin(2.0 * Math.PI * v);
    spare = z1;
    return mean + std * z0;
  }

  function randnArray(length, std = 1) {
    const out = new Float32Array(length);
    for (let i = 0; i < length; i++) {
      out[i] = nextGaussian(0, std);
    }
    return out;
  }

  return { nextUniform, nextGaussian, randnArray };
}
