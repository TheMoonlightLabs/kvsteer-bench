/**
 * Uniform asymmetric group-wise quantization for KV cache tensors.
 * Supports bitwidths: 2, 3, 4, 5, 6, 8, and 32 (exact FP32 bypass).
 */

export const SUPPORTED_BITS = [2, 3, 4, 5, 6, 8, 32];

export function quantizeDequantize(src, bits, groupSize = 16) {
  if (!SUPPORTED_BITS.includes(bits)) {
    throw new Error(`Unsupported bitwidth: ${bits}. Supported: ${SUPPORTED_BITS.join(', ')}`);
  }
  const n = src.length;
  const out = new Float32Array(n);
  if (bits === 32) {
    out.set(src);
    return { dequant: out, mse: 0 };
  }

  const levels = (1 << bits) - 1;
  let sqErr = 0;

  for (let start = 0; start < n; start += groupSize) {
    const end = Math.min(start + groupSize, n);
    let minVal = src[start];
    let maxVal = src[start];
    for (let i = start + 1; i < end; i++) {
      const v = src[i];
      if (v < minVal) minVal = v;
      if (v > maxVal) maxVal = v;
    }

    const range = maxVal - minVal;
    if (range < 1e-12) {
      for (let i = start; i < end; i++) {
        out[i] = minVal;
      }
      continue;
    }

    const scale = range / levels;
    const invScale = 1 / scale;
    for (let i = start; i < end; i++) {
      const v = src[i];
      const q = Math.round((v - minVal) * invScale);
      const clamped = q < 0 ? 0 : q > levels ? levels : q;
      const dq = minVal + clamped * scale;
      out[i] = dq;
      const diff = v - dq;
      sqErr += diff * diff;
    }
  }

  return { dequant: out, mse: n > 0 ? sqErr / n : 0 };
}

export function meanBits(config) {
  let sum = 0;
  for (let i = 0; i < config.length; i++) sum += config[i];
  return sum / config.length;
}

/**
 * Orthonormal Fast Walsh-Hadamard Transform (FWHT) over power-of-2 slices.
 * Preserves inner products: dot(fwht(q), fwht(k)) === dot(q, k).
 */
export function fwhtBlocks(src, blockSize) {
  if (!Number.isInteger(blockSize) || blockSize <= 0 || (blockSize & (blockSize - 1)) !== 0) {
    throw new Error(`fwhtBlocks requires positive power-of-2 integer blockSize, got ${blockSize}`);
  }
  if (src.length % blockSize !== 0) {
    throw new Error(`fwhtBlocks requires src.length (${src.length}) to be a multiple of blockSize (${blockSize})`);
  }
  const out = new Float32Array(src);
  const invSqrt = 1 / Math.sqrt(blockSize);

  for (let base = 0; base < out.length; base += blockSize) {
    for (let h = 1; h < blockSize; h <<= 1) {
      for (let i = 0; i < blockSize; i += h << 1) {
        for (let j = i; j < i + h; j++) {
          const x = out[base + j];
          const y = out[base + j + h];
          out[base + j] = x + y;
          out[base + j + h] = x - y;
        }
      }
    }
    for (let i = 0; i < blockSize; i++) {
      out[base + i] *= invSqrt;
    }
  }
  return out;
}
