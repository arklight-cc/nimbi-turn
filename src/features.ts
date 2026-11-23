/**
 * Smart Turn's input features: Whisper's log-mel (80 bins x 800 frames = 8 s at 16 kHz).
 * Same steps as the official inference code (inference.py): take the last 8 seconds, pad silence in
 * front when shorter, normalize the whole clip to zero mean and unit variance, then transform.
 */
const SR = 16000;
const N_FFT = 400;
const HOP = 160;
export const N_MELS = 80;
const SECONDS = 8;
const SAMPLES = SR * SECONDS;
export const FRAMES = SAMPLES / HOP; // 800
const BINS = N_FFT / 2 + 1; // 201

/** Frequency to mel (slaney, as in Whisper and librosa). */
function hzToMel(f: number): number {
  const minLog = 1000;
  const logStep = Math.log(6.4) / 27;
  return f < minLog ? (3 * f) / 200 : 15 + Math.log(f / minLog) / logStep;
}
function melToHz(m: number): number {
  const minLog = 1000;
  const logStep = Math.log(6.4) / 27;
  return m < 15 ? (200 * m) / 3 : minLog * Math.exp(logStep * (m - 15));
}

/** Triangular mel filters (80 x 201, slaney normalization). */
function melFilters(): Float32Array {
  const pts = Array.from({ length: N_MELS + 2 }, (_, i) => melToHz(hzToMel(0) + ((hzToMel(SR / 2) - hzToMel(0)) * i) / (N_MELS + 1)));
  const fft = Array.from({ length: BINS }, (_, k) => (k * SR) / N_FFT);
  const w = new Float32Array(N_MELS * BINS);
  for (let m = 0; m < N_MELS; m++) {
    const [lo, c, hi] = [pts[m]!, pts[m + 1]!, pts[m + 2]!];
    const norm = 2 / (hi - lo);
    for (let k = 0; k < BINS; k++) {
      const down = (fft[k]! - lo) / (c - lo);
      const up = (hi - fft[k]!) / (hi - c);
      w[m * BINS + k] = Math.max(0, Math.min(down, up)) * norm;
    }
  }
  return w;
}

/**
 * A 400-point discrete Fourier transform, split as 400 = 2x2x2x2x5x5 (computed directly, one check took 170 to 280 ms).
 * Reads re and im, writes outRe and outIm.
 */
function fft(re: Float64Array, im: Float64Array, n: number, stride: number, off: number, outRe: Float64Array, outIm: Float64Array, outOff: number): void {
  if (n === 1) {
    outRe[outOff] = re[off]!;
    outIm[outOff] = im[off]!;
    return;
  }
  const p = n % 2 === 0 ? 2 : n % 5 === 0 ? 5 : n; // 400 has only the factors 2 and 5
  const m = n / p;
  // transform the p parts (from off + r*stride, every stride*p) with m points each, into outRe[outOff + r*m ...]
  for (let r = 0; r < p; r++) fft(re, im, m, stride * p, off + r * stride, outRe, outIm, outOff + r * m);
  // combine them
  const tr = new Float64Array(p);
  const ti = new Float64Array(p);
  for (let k = 0; k < m; k++) {
    for (let r = 0; r < p; r++) {
      tr[r] = outRe[outOff + r * m + k]!;
      ti[r] = outIm[outOff + r * m + k]!;
    }
    for (let q = 0; q < p; q++) {
      const kk = k + q * m;
      let sr = 0;
      let si = 0;
      for (let r = 0; r < p; r++) {
        const j = (r * kk * (N_FFT / n)) % N_FFT; // twiddle factors come from the table
        const c = TW_COS[j]!;
        const s = TW_SIN[j]!;
        sr += tr[r]! * c - ti[r]! * s;
        si += tr[r]! * s + ti[r]! * c;
      }
      outRe[outOff + kk] = sr;
      outIm[outOff + kk] = si;
    }
  }
}

/** Twiddle table (real and imaginary parts of exp(-2πi j/400)). */
const TW_COS = Float64Array.from({ length: N_FFT }, (_, j) => Math.cos((-2 * Math.PI * j) / N_FFT));
const TW_SIN = Float64Array.from({ length: N_FFT }, (_, j) => Math.sin((-2 * Math.PI * j) / N_FFT));

let tables: { filters: Float32Array; win: Float32Array } | null = null;
function getTables() {
  if (tables) return tables;
  // periodic Hann window (same as torch.hann_window(400))
  const win = Float32Array.from({ length: N_FFT }, (_, n) => 0.5 - 0.5 * Math.cos((2 * Math.PI * n) / N_FFT));
  tables = { filters: melFilters(), win };
  return tables;
}

/** Turns 16 kHz mono audio into Smart Turn's input (80 x 800 log-mel). */
export function turnFeatures(audio: Float32Array): Float32Array {
  // the last 8 seconds, padded with silence in front when shorter
  const x = new Float32Array(SAMPLES);
  const src = audio.length > SAMPLES ? audio.subarray(audio.length - SAMPLES) : audio;
  x.set(src, SAMPLES - src.length);
  // zero mean, unit variance (do_normalize)
  let mean = 0;
  for (const v of x) mean += v;
  mean /= SAMPLES;
  let vr = 0;
  for (const v of x) vr += (v - mean) ** 2;
  const sd = Math.sqrt(vr / SAMPLES + 1e-7);
  for (let i = 0; i < SAMPLES; i++) x[i] = (x[i]! - mean) / sd;
  // reflect-pad 200 samples on each side (center=True, reflect)
  const pad = N_FFT / 2;
  const padded = new Float32Array(SAMPLES + 2 * pad);
  padded.set(x, pad);
  for (let i = 0; i < pad; i++) {
    padded[pad - 1 - i] = x[i + 1]!;
    padded[pad + SAMPLES + i] = x[SAMPLES - 2 - i]!;
  }
  const { filters, win } = getTables();
  const out = new Float32Array(N_MELS * FRAMES);
  const re = new Float64Array(N_FFT);
  const im = new Float64Array(N_FFT);
  const oRe = new Float64Array(N_FFT);
  const oIm = new Float64Array(N_FFT);
  const mel = new Float32Array(N_MELS);
  // frames made only of the padded silence are all the same, so compute one (most frames, for short utterances)
  const silentUntil = SAMPLES - src.length + pad; // in padded, everything before this is silence (a constant after normalizing)
  let silent: Float32Array | null = null;
  let max = -Infinity;
  // of the 801 frames, the last is dropped (as in Whisper)
  for (let t = 0; t < FRAMES; t++) {
    const off = t * HOP;
    // a frame inside the silence that does not touch the reflected head (first 200)
    const flat = off >= pad && off + N_FFT <= silentUntil;
    if (flat && silent) {
      for (let m = 0; m < N_MELS; m++) out[m * FRAMES + t] = silent[m]!;
      continue;
    }
    for (let n = 0; n < N_FFT; n++) {
      re[n] = padded[off + n]! * win[n]!;
      im[n] = 0;
    }
    fft(re, im, N_FFT, 1, 0, oRe, oIm, 0);
    for (let m = 0; m < N_MELS; m++) {
      let s = 0;
      const b = m * BINS;
      for (let k = 0; k < BINS; k++) {
        const w = filters[b + k]!;
        if (w) s += w * (oRe[k]! * oRe[k]! + oIm[k]! * oIm[k]!);
      }
      mel[m] = Math.log10(Math.max(s, 1e-10));
    }
    if (flat) silent = Float32Array.from(mel);
    for (let m = 0; m < N_MELS; m++) {
      out[m * FRAMES + t] = mel[m]!;
      if (mel[m]! > max) max = mel[m]!;
    }
  }
  for (let i = 0; i < out.length; i++) out[i] = (Math.max(out[i]!, max - 8) + 4) / 4;
  return out;
}

