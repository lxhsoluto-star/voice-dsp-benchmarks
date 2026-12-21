/**
 * Resonance, compared only with yourself (experimental; evaluation in docs/RESONANCE-EVAL.md).
 *
 * A take's long-term spectral envelope: every voiced frame's spectrum is cepstrally smoothed (harmonics removed, so the
 * pitch drops out), put on a log-frequency axis and averaged. Making the vocal tract sound "smaller / brighter" moves
 * the whole envelope up that axis; `envShift` finds how far one take's envelope sits from another's. It is blind to
 * pitch and to microphone tilt, but it means nothing between two different people — only against your own earlier take
 * on the same device and text.
 *
 * Shared with scripts/resonance-eval/metrics.ts, so the evaluation numbers describe this exact code.
 */
import type { Frame } from './stats';
import { HOP, WINDOW } from './track';
import { ANALYSIS_RATE, decimate } from './yin';

// ---------- FFT (radix-2, in place) ----------
export function fft(re: Float64Array, im: Float64Array): void {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j]!, re[i]!];
      [im[i], im[j]] = [im[j]!, im[i]!];
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len;
    const wr = Math.cos(ang), wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let k = 0; k < len / 2; k++) {
        const a = i + k, b = a + len / 2;
        const tr = re[b]! * cr - im[b]! * ci, ti = re[b]! * ci + im[b]! * cr;
        re[b] = re[a]! - tr; im[b] = im[a]! - ti;
        re[a] = re[a]! + tr; im[a] = im[a]! + ti;
        const nr = cr * wr - ci * wi;
        ci = cr * wi + ci * wr; cr = nr;
      }
    }
  }
}

const HANN = Float64Array.from({ length: WINDOW }, (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (WINDOW - 1)));
/** FFT bin width at the analysis rate: 31.25 Hz. */
export const BIN = ANALYSIS_RATE / WINDOW;
/** Quefrency samples kept: 1.25 ms at 16 kHz, below the 2 ms period of a 500 Hz voice, so harmonics are smoothed away. */
const LIFTER = 20;

/** Power spectrum (0..WINDOW/2) of a Hann-windowed frame, and its cepstrally smoothed natural-log envelope. */
export function frameSpectrum(frame: Float32Array): { power: Float64Array; logEnv: Float64Array } {
  const re = new Float64Array(WINDOW), im = new Float64Array(WINDOW);
  for (let i = 0; i < WINDOW; i++) re[i] = frame[i]! * HANN[i]!;
  fft(re, im);
  const half = WINDOW / 2;
  const power = new Float64Array(half + 1);
  for (let k = 0; k <= half; k++) power[k] = re[k]! * re[k]! + im[k]! * im[k]!;
  // real cepstrum → lifter → smoothed log envelope
  const cr = new Float64Array(WINDOW), ci = new Float64Array(WINDOW);
  for (let k = 0; k < WINDOW; k++) cr[k] = Math.log(power[k <= half ? k : WINDOW - k]! + 1e-12);
  fft(cr, ci); // symmetric real input → real cepstrum (scaled by N)
  for (let q = 0; q < WINDOW; q++) {
    if ((q <= half ? q : WINDOW - q) >= LIFTER) { cr[q] = 0; ci[q] = 0; } else ci[q] = -ci[q]!;
  }
  fft(cr, ci); // conj trick: forward FFT of conj = N · conj(IFFT)
  const logEnv = new Float64Array(half + 1);
  for (let k = 0; k <= half; k++) logEnv[k] = cr[k]! / WINDOW;
  return { power, logEnv };
}

// ---------- long-term envelope on a log-frequency axis ----------
/** 160 log-spaced points 250–5500 Hz (≈2% apart). A uniform formant scaling is a shift along this axis. */
export const GRID_LO = 250, GRID_HI = 5500, GRID_N = 160;
export const GRID_STEP = Math.log(GRID_HI / GRID_LO) / (GRID_N - 1);
const gridHz = Array.from({ length: GRID_N }, (_, i) => GRID_LO * Math.exp(i * GRID_STEP));

/** Adds `logEnv` (per FFT bin) onto `out` (per grid point), linearly interpolated. */
export function addOnGrid(logEnv: Float64Array, out: Float64Array): void {
  for (let i = 0; i < GRID_N; i++) {
    const b = gridHz[i]! / BIN, b0 = Math.floor(b), fr = b - b0;
    out[i] = out[i]! + logEnv[b0]! * (1 - fr) + logEnv[b0 + 1]! * fr;
  }
}

/**
 * Voiced power 4.2–5.5 kHz over 0.3–3.4 kHz, in dB, below which the take has no high band to compare. On the 80
 * LibriSpeech recordings it was −42 dB at the lowest (−48 dB with the highs turned down 6 dB, a dull mic) and −91 dB at
 * the highest once everything above 4 kHz was removed (an 8 kHz file).
 */
export const MIN_HIGH_BAND_DB = -65;

/** Longest file the resonance test reads: it compares readings of one short text, not recordings of whole calls. */
export const MAX_RESONANCE_FILE_SECONDS = 120;

/** Seconds of voice a comparison needs: at 3 s the envelope still wanders more than two takes differ (RESONANCE-EVAL §6). */
export const MIN_RESONANCE_SECONDS = 5;

/**
 * Mean envelope (dB per grid point) over the voiced frames of a take; `frames` is trackSamples' output for the same
 * input, so frame k starts at k·HOP of the decimated signal. Null when the take has no voiced frame or nothing above
 * 4 kHz: an 8 kHz file, a phone call or a headset in call mode. The browser resamples those to 44.1/48 kHz before we
 * see them, so the sample rate alone cannot tell; the voice's own high band does (MIN_HIGH_BAND_DB).
 */
const LOW_BAND = [Math.ceil(300 / BIN), Math.floor(3400 / BIN)] as const;
const HIGH_BAND = [Math.ceil(4200 / BIN), Math.floor(5500 / BIN)] as const;

export function takeEnvelope(input: Float32Array, sampleRate: number, frames: Frame[]): { env: number[]; voicedSeconds: number } | null {
  const { data, rate } = decimate(input, sampleRate);
  if (rate !== ANALYSIS_RATE) return null;
  const sum = new Float64Array(GRID_N);
  let n = 0, low = 0, high = 0;
  for (let k = 0; k < frames.length; k++) {
    if (frames[k]!.hz === null) continue;
    const s = k * HOP;
    if (s + WINDOW > data.length) break;
    const { power, logEnv } = frameSpectrum(data.subarray(s, s + WINDOW));
    addOnGrid(logEnv, sum);
    for (let b = LOW_BAND[0]; b <= LOW_BAND[1]; b++) low += power[b]!;
    for (let b = HIGH_BAND[0]; b <= HIGH_BAND[1]; b++) high += power[b]!;
    n++;
  }
  if (!n || !(10 * Math.log10(high / low) >= MIN_HIGH_BAND_DB)) return null;
  return { env: Array.from(sum, (v) => (v / n) * (10 / Math.LN10)), voicedSeconds: (n * HOP) / ANALYSIS_RATE };
}

// ---------- shift between two envelopes ----------
const detrend = (y: number[]) => {
  const n = y.length, mx = (n - 1) / 2, my = y.reduce((a, b) => a + b, 0) / n;
  let sxy = 0, sxx = 0;
  y.forEach((v, i) => { sxy += (i - mx) * (v - my); sxx += (i - mx) ** 2; });
  const b = sxy / sxx;
  return y.map((v, i) => v - my - b * (i - mx));
};

/**
 * ln of the frequency scale factor s that best maps `ref` onto `env` (env(f) ≈ ref(f / s)), searched over ±30%.
 * Both are detrended (straight line in dB vs log f) over the compared band so tilt / mic slope does not count.
 * Compared band: `band` Hz of `env` (default 350–4500).
 */
export function envShift(env: ArrayLike<number>, ref: ArrayLike<number>, band: [number, number] = [350, 4500]): number {
  const lo = Math.ceil(Math.log(band[0] / GRID_LO) / GRID_STEP), hi = Math.floor(Math.log(band[1] / GRID_LO) / GRID_STEP);
  const a = detrend(Array.from({ length: hi - lo + 1 }, (_, i) => env[lo + i]!));
  const at = (x: number) => { const i = Math.max(0, Math.min(GRID_N - 1.001, x)), i0 = Math.floor(i); return ref[i0]! * (1 - (i - i0)) + ref[i0 + 1]! * (i - i0); };
  const score = (sh: number) => {
    const b = detrend(a.map((_, i) => at(lo + i - sh)));
    let ab = 0, aa = 0, bb = 0;
    a.forEach((v, i) => { ab += v * b[i]!; aa += v * v; bb += b[i]! * b[i]!; });
    return ab / Math.sqrt(aa * bb);
  };
  const maxSh = Math.log(1.3) / GRID_STEP;
  let best = 0, bestS = -Infinity;
  for (let sh = -maxSh; sh <= maxSh; sh += 0.25) { const v = score(sh); if (v > bestS) { bestS = v; best = sh; } }
  for (let d = 0.125; d > 0.01; d /= 2) for (const sh of [best - d, best + d]) { const v = score(sh); if (v > bestS) { bestS = v; best = sh; } }
  return best * GRID_STEP;
}

/**
 * How much two ordinary readings by the same person differ: 90th percentile of |shift| between two different texts
 * (RESONANCE-EVAL §4, 40 LibriSpeech speakers). Inside it, a change cannot be told from take-to-take wobble.
 */
export const SELF_WOBBLE = 0.034;

export type ShiftWord = 'same' | 'higher' | 'lower';

/** Percent change of the resonance scale (+ = higher / brighter) and its word against SELF_WOBBLE. */
export function describeShift(lnShift: number): { pct: number; word: ShiftWord } {
  const pct = (Math.exp(lnShift) - 1) * 100;
  return { pct, word: Math.abs(pct) < SELF_WOBBLE * 100 ? 'same' : pct > 0 ? 'higher' : 'lower' };
}
