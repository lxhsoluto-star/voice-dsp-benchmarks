/**
 * Fundamental-frequency (F0) estimation with YIN (de Cheveigné & Kawahara, JASA 2002): difference function →
 * cumulative-mean-normalised difference → first dip under the threshold → parabolic interpolation.
 * Pure: no DOM, no Web Audio. Live mic frames and decoded files both come through here.
 *
 * Input is decimated to ~16 kHz first (`decimate`): voice F0 tops out near 1.1 kHz even for a soprano's C6,
 * and the difference function costs O(window × maxLag), so analysing at 48 kHz would be 9× the work for nothing.
 */

export interface PitchOptions {
  minHz: number;
  maxHz: number;
  /** YIN absolute threshold on the normalised difference; 0.10–0.20 in the paper. */
  threshold?: number;
  /** Frames quieter than this RMS are silence, not unvoiced speech. */
  minRms?: number;
}

export interface Pitch {
  hz: number;
  /** 1 − d′(τ): near 1 for a clean periodic signal. */
  clarity: number;
}

export const ANALYSIS_RATE = 16000;

const TAPS = 31;
const kernels = new Map<number, Float32Array>();
/** Hamming-windowed sinc low-pass at 7 kHz for `rate`, normalised to unit gain. */
function lowpass(rate: number): Float32Array {
  let h = kernels.get(rate);
  if (h) return h;
  h = new Float32Array(TAPS);
  const fc = 7000 / rate;
  const m = (TAPS - 1) / 2;
  let sum = 0;
  for (let i = 0; i < TAPS; i++) {
    const k = i - m;
    const sinc = k === 0 ? 2 * fc : Math.sin(2 * Math.PI * fc * k) / (Math.PI * k);
    h[i] = sinc * (0.54 - 0.46 * Math.cos((2 * Math.PI * i) / (TAPS - 1)));
    sum += h[i]!;
  }
  for (let i = 0; i < TAPS; i++) h[i] = h[i]! / sum;
  kernels.set(rate, h);
  return h;
}

/**
 * Low-pass + resample to exactly ANALYSIS_RATE, so a window means the same 32 ms on a 44.1 kHz laptop and a 48 kHz
 * phone. Was a box filter dropping to rate/round(rate/16k): aliased, and 14.7 kHz on 44.1 kHz devices (scripts/f0-eval).
 * Output sample i sits at input position i·step + (TAPS−1)/2.
 */
/** The rate `decimate` delivers for `sampleRate` input: 16 kHz, or the input rate when it is already at or below. */
export const analysisRate = (sampleRate: number) => (sampleRate <= ANALYSIS_RATE * 1.05 ? sampleRate : ANALYSIS_RATE);

export function decimate(input: Float32Array, sampleRate: number): { data: Float32Array; rate: number } {
  if (analysisRate(sampleRate) === sampleRate) return { data: input, rate: sampleRate };
  const h = lowpass(sampleRate);
  const step = sampleRate / ANALYSIS_RATE;
  const n = Math.max(0, Math.floor((input.length - TAPS - 1) / step) + 1);
  const out = new Float32Array(n);
  const at = (p: number) => {
    let s = 0;
    for (let i = 0; i < TAPS; i++) s += h[i]! * input[p + i]!;
    return s;
  };
  for (let i = 0; i < n; i++) {
    const p = i * step;
    const p0 = Math.floor(p);
    const fr = p - p0;
    out[i] = fr === 0 ? at(p0) : at(p0) * (1 - fr) + at(p0 + 1) * fr;
  }
  return { data: out, rate: ANALYSIS_RATE };
}

/** Input samples `decimate` needs to produce `n` output samples at `sampleRate`. */
export const inputFor = (n: number, sampleRate: number) =>
  analysisRate(sampleRate) === sampleRate ? n : Math.ceil((n - 1) * (sampleRate / ANALYSIS_RATE)) + TAPS + 2;

export function rms(buf: Float32Array): number {
  let s = 0;
  for (let i = 0; i < buf.length; i++) s += buf[i]! * buf[i]!;
  return Math.sqrt(s / buf.length);
}

/** One frame → its F0, or null for silence / unvoiced sound (s, f, breath) / no clear period. */
export function detectPitch(buf: Float32Array, rate: number, opts: PitchOptions): Pitch | null {
  return detectPitchPair(buf, rate, opts, opts.threshold ?? 0.15).strict;
}

/**
 * One difference function, read at two thresholds. `strict` is plain YIN; `loose` is YIN at `looseThreshold`
 * (same first-dip rule), which finds more of the weak, moving periods at phrase ends — and more octave slips, so a
 * caller only trusts it next to a strict frame of similar pitch (`track.ts`).
 */
export function detectPitchPair(
  buf: Float32Array,
  rate: number,
  opts: PitchOptions,
  looseThreshold: number,
): { strict: Pitch | null; loose: Pitch | null } {
  const none = { strict: null, loose: null };
  const threshold = opts.threshold ?? 0.15;
  if (rms(buf) < (opts.minRms ?? 0.01)) return none;
  const tauMin = Math.max(2, Math.floor(rate / opts.maxHz));
  const tauMax = Math.min(Math.ceil(rate / opts.minHz), Math.floor(buf.length / 2));
  if (tauMax <= tauMin + 1) return none;
  const w = buf.length - tauMax;

  const d = new Float32Array(tauMax + 1);
  for (let tau = 1; tau <= tauMax; tau++) {
    let s = 0;
    for (let i = 0; i < w; i++) {
      const x = buf[i]! - buf[i + tau]!;
      s += x * x;
    }
    d[tau] = s;
  }
  // Cumulative mean normalisation: d′(0) = 1, d′(τ) = d(τ) / ((1/τ) Σ d(j)).
  const n = new Float32Array(tauMax + 1);
  n[0] = 1;
  let run = 0;
  for (let tau = 1; tau <= tauMax; tau++) {
    run += d[tau]!;
    n[tau] = run === 0 ? 1 : (d[tau]! * tau) / run;
  }

  const pick = (th: number): Pitch | null => {
    let tau = -1;
    for (let t = tauMin; t <= tauMax; t++) {
      if (n[t]! < th) {
        while (t + 1 <= tauMax && n[t + 1]! < n[t]!) t++;
        tau = t;
        break;
      }
    }
    if (tau < 0) return null;
    // Parabolic interpolation around the dip for sub-sample period.
    let better = tau;
    if (tau > 1 && tau < tauMax) {
      const a = n[tau - 1]!;
      const b = n[tau]!;
      const c = n[tau + 1]!;
      const den = a - 2 * b + c;
      if (den !== 0) better = tau + (a - c) / (2 * den);
    }
    const hz = rate / better;
    if (hz < opts.minHz || hz > opts.maxHz) return null;
    return { hz, clarity: 1 - n[tau]! };
  };
  const strict = pick(threshold);
  return { strict, loose: strict ?? (looseThreshold > threshold ? pick(looseThreshold) : null) };
}

/**
 * Centred median over `k` frames that never reaches across a gap (silence separates two phrases, not one note).
 * Removes single-frame octave slips without lagging a real glide much.
 */
export function medianSmooth(values: (number | null)[], k = 5): (number | null)[] {
  const half = Math.floor(k / 2);
  return values.map((v, i) => {
    if (v === null) return null;
    const win: number[] = [v];
    for (let j = i - 1; j >= i - half && values[j] != null; j--) win.push(values[j]!);
    for (let j = i + 1; j <= i + half && values[j] != null; j++) win.push(values[j]!);
    win.sort((a, b) => a - b);
    return win[Math.floor(win.length / 2)]!;
  });
}
