/**
 * Resonance candidates, plain TS on the site's 16 kHz decimated samples (prototype — not used by web/).
 * Frames line up with track.ts: frame k spans [k·HOP, k·HOP + WINDOW) at 16 kHz, centre (k·HOP + WINDOW/2)/16000 s,
 * and only frames that the site's trackSamples calls voiced are used.
 *
 *  centroid     power-weighted spectral centroid 0–8 kHz of a 32 ms Hann frame (baseline)
 *  envCentroid  same, on a cepstrally smoothed envelope (keep quefrency < 1.25 ms: below the 2 ms period of a
 *               500 Hz voice, so harmonics are smoothed away), 300–5000 Hz — the "F0-corrected centroid" candidate
 *  ltasTilt     long-term average spectrum over voiced frames: dB(1–4 kHz) − dB(0–1 kHz)
 *  F1..F4       Burg LPC formants, Praat-style: resample to 2 × ceiling, pre-emphasis from 50 Hz, Gaussian window
 *               (25 ms effective / 50 ms physical), order 10, every root in (50, ceiling − 50) Hz in order
 *  fMean        per-frame geometric mean of F1–F3
 *  env         mean cepstrally smoothed log envelope over voiced frames on a log-frequency grid; `envShift`
 *               gives its scale factor against a reference (another session, or a corpus template)
 *  dF           per-frame formant spacing, least squares Fi ≈ (i − ½)·ΔF over F1..F4 (Reby & McComb 2003);
 *               apparent vocal-tract length = c / (2ΔF)
 */
import { ANALYSIS_RATE, decimate } from '../../src/dsp/yin';
import { WINDOW, HOP } from '../../src/dsp/track';
import { addOnGrid as onGrid, BIN, frameSpectrum, GRID_N } from '../../src/dsp/resonance';

export const RATE = ANALYSIS_RATE;

// FFT, cepstral envelope, log-frequency grid and envShift live in web/src/core/resonance.ts (the site runs them).
export { fft, envShift, GRID_LO, GRID_HI, GRID_N, GRID_STEP } from '../../src/dsp/resonance';

export interface SpectralFrame { centroid: number; envCentroid: number; power: Float64Array; logEnv: Float64Array }

export function spectral(frame: Float32Array): SpectralFrame {
  const { power, logEnv } = frameSpectrum(frame);
  let num = 0, den = 0;
  for (let k = 0; k < power.length; k++) { num += k * BIN * power[k]!; den += power[k]!; }
  let en = 0, ed = 0;
  for (let k = Math.ceil(300 / BIN); k <= Math.floor(5000 / BIN); k++) {
    const p = Math.exp(logEnv[k]!);
    en += k * BIN * p; ed += p;
  }
  return { centroid: den > 0 ? num / den : NaN, envCentroid: ed > 0 ? en / ed : NaN, power, logEnv };
}

// ---------- resampling for LPC ----------
/** Windowed-sinc resampler (Hann, ±16 zero crossings of the output Nyquist). */
export function resample(x: Float32Array, from: number, to: number): Float64Array {
  const ratio = from / to;
  const n = Math.floor(x.length / ratio);
  const y = new Float64Array(n);
  const fc = Math.min(1, to / from) * 0.95; // cutoff as a fraction of input Nyquist
  const half = Math.ceil(16 / fc);
  for (let i = 0; i < n; i++) {
    const t = i * ratio;
    const c = Math.floor(t);
    let s = 0;
    for (let j = c - half + 1; j <= c + half; j++) {
      if (j < 0 || j >= x.length) continue;
      const d = t - j;
      const arg = Math.PI * fc * d;
      const sinc = d === 0 ? 1 : Math.sin(arg) / arg;
      const w = 0.5 + 0.5 * Math.cos((Math.PI * d) / (half + 1));
      s += x[j]! * fc * sinc * w;
    }
    y[i] = s;
  }
  return y;
}

// ---------- Burg LPC + polynomial roots ----------
export function burg(x: Float64Array, order: number): Float64Array {
  const N = x.length;
  const f = Float64Array.from(x), b = Float64Array.from(x);
  let a = new Float64Array([1]);
  for (let m = 0; m < order; m++) {
    let num = 0, den = 0;
    for (let n = m + 1; n < N; n++) { num += f[n]! * b[n - 1]!; den += f[n]! * f[n]! + b[n - 1]! * b[n - 1]!; }
    const k = den > 0 ? (-2 * num) / den : 0;
    const na = new Float64Array(m + 2);
    for (let i = 0; i <= m + 1; i++) na[i] = (a[i] ?? 0) + k * (a[m + 1 - i] ?? 0);
    a = na;
    for (let n = N - 1; n >= m + 1; n--) {
      const tf = f[n]!;
      f[n] = tf + k * b[n - 1]!;
      b[n] = b[n - 1]! + k * tf;
    }
  }
  return a;
}

/** Roots of z^p + a1 z^(p−1) + … + ap (Aberth–Ehrlich). Returns [re, im] pairs. */
export function roots(a: Float64Array): [number, number][] {
  const p = a.length - 1;
  const zr = new Float64Array(p), zi = new Float64Array(p);
  for (let i = 0; i < p; i++) { const t = (2 * Math.PI * (i + 0.25)) / p + 0.4; zr[i] = 0.9 * Math.cos(t); zi[i] = 0.9 * Math.sin(t); }
  const evalP = (xr: number, xi: number) => {
    // Horner for P and P'
    let pr = 1, pi = 0, dr = 0, di = 0;
    for (let k = 1; k <= p; k++) {
      const ndr = dr * xr - di * xi + pr, ndi = dr * xi + di * xr + pi;
      dr = ndr; di = ndi;
      const npr = pr * xr - pi * xi + a[k]!, npi = pr * xi + pi * xr;
      pr = npr; pi = npi;
    }
    return [pr, pi, dr, di] as const;
  };
  for (let it = 0; it < 80; it++) {
    let maxStep = 0;
    for (let i = 0; i < p; i++) {
      const [pr, pi, dr, di] = evalP(zr[i]!, zi[i]!);
      const dd = dr * dr + di * di;
      if (dd === 0) continue;
      // ratio = P/P'
      const rr = (pr * dr + pi * di) / dd, ri = (pi * dr - pr * di) / dd;
      let sr = 0, si = 0;
      for (let j = 0; j < p; j++) {
        if (j === i) continue;
        const ur = zr[i]! - zr[j]!, ui = zi[i]! - zi[j]!;
        const uu = ur * ur + ui * ui || 1e-30;
        sr += ur / uu; si += -ui / uu;
      }
      // w = ratio / (1 − ratio·s)
      const qr = 1 - (rr * sr - ri * si), qi = -(rr * si + ri * sr);
      const qq = qr * qr + qi * qi || 1e-30;
      const wr = (rr * qr + ri * qi) / qq, wi = (ri * qr - rr * qi) / qq;
      zr[i] = zr[i]! - wr; zi[i] = zi[i]! - wi;
      maxStep = Math.max(maxStep, Math.abs(wr) + Math.abs(wi));
    }
    if (maxStep < 1e-10) break;
  }
  return Array.from({ length: p }, (_, i) => [zr[i]!, zi[i]!] as [number, number]);
}

export interface LpcOptions { ceiling: number; order?: number }

/** Formant frequencies (Hz, ascending) per requested frame centre (seconds). */
export function lpcFormants(x16: Float32Array, centres: number[], o: LpcOptions): number[][] {
  const fs = 2 * o.ceiling;
  const y = resample(x16, RATE, fs);
  const alpha = Math.exp((-2 * Math.PI * 50) / fs);
  for (let i = y.length - 1; i > 0; i--) y[i] = y[i]! - alpha * y[i - 1]!;
  const L = Math.round(0.05 * fs); // physical window 2 × 25 ms
  const win = Float64Array.from({ length: L }, (_, i) => {
    const e = Math.exp(-12);
    const d = (i - (L - 1) / 2) / (L + 1);
    return (Math.exp(-48 * d * d) - e) / (1 - e);
  });
  const order = o.order ?? 10;
  return centres.map((t) => {
    const s = Math.round(t * fs - L / 2);
    if (s < 0 || s + L > y.length) return [];
    const fr = new Float64Array(L);
    for (let i = 0; i < L; i++) fr[i] = y[s + i]! * win[i]!;
    const a = burg(fr, order);
    const out: number[] = [];
    for (const [re, im] of roots(a)) {
      if (im <= 0) continue;
      const f = (Math.atan2(im, re) * fs) / (2 * Math.PI);
      if (f > 50 && f < o.ceiling - 50) out.push(f);
    }
    return out.sort((p, q) => p - q);
  });
}

/** ΔF by least squares through the origin, Fi ≈ (i − ½)·ΔF, i = 1..n. */
export function spacing(fs: number[]): number {
  let num = 0, den = 0;
  fs.forEach((f, i) => { const k = i + 0.5; num += f * k; den += k * k; });
  return num / den;
}

const PREFIX_SECONDS = [3, 5, 8];
const PREFIX_FRAMES = PREFIX_SECONDS.map((s) => Math.round(s / 0.016));

export interface FrameMetrics {
  t: number; f0: number; centroid: number; envCentroid: number;
  F1: number | null; F2: number | null; F3: number | null; F4: number | null;
}

/**
 * Per-voiced-frame metrics for one recording. `voiced[k]` is the site's F0 for frame k (null = not voiced),
 * from trackSamples on the same input. Also returns the LTAS tilt over voiced frames.
 */
export function analyse(input: Float32Array, sampleRate: number, voiced: (number | null)[], lpc: LpcOptions) {
  const { data } = decimate(input, sampleRate);
  const frames: FrameMetrics[] = [];
  const ltas = new Float64Array(WINDOW / 2 + 1);
  const env = new Float64Array(GRID_N);
  const envPrefix: Record<number, number[]> = {}; // envelope after the first 3 / 5 / 8 voiced seconds
  const centres: number[] = [];
  for (let k = 0; k < voiced.length; k++) {
    const f0 = voiced[k];
    if (f0 == null) continue;
    const s = k * HOP;
    if (s + WINDOW > data.length) break;
    const sp = spectral(data.subarray(s, s + WINDOW));
    for (let i = 0; i < ltas.length; i++) ltas[i] = ltas[i]! + sp.power[i]!;
    onGrid(sp.logEnv, env);
    if (PREFIX_FRAMES.includes(frames.length + 1)) envPrefix[PREFIX_SECONDS[PREFIX_FRAMES.indexOf(frames.length + 1)]!] = Array.from(env, (v) => (v / (frames.length + 1)) * (10 / Math.LN10));
    const t = (s + WINDOW / 2) / RATE;
    centres.push(t);
    frames.push({ t, f0, centroid: sp.centroid, envCentroid: sp.envCentroid, F1: null, F2: null, F3: null, F4: null });
  }
  const fm = lpcFormants(data, centres, lpc);
  fm.forEach((f, i) => {
    const fr = frames[i]!;
    fr.F1 = f[0] ?? null; fr.F2 = f[1] ?? null; fr.F3 = f[2] ?? null; fr.F4 = f[3] ?? null;
  });
  const band = (lo: number, hi: number) => {
    let s = 0;
    for (let i = Math.ceil(lo / BIN); i <= Math.floor(hi / BIN); i++) s += ltas[i]!;
    return s;
  };
  const ltasTilt = 10 * Math.log10(band(1000, 4000) / band(0, 1000));
  for (let i = 0; i < GRID_N; i++) env[i] = (env[i]! / Math.max(1, frames.length)) * (10 / Math.LN10); // mean dB
  return { frames, ltasTilt, env, envPrefix };
}

export const median = (a: number[]) => {
  const s = a.filter((v) => Number.isFinite(v)).sort((p, q) => p - q);
  if (!s.length) return NaN;
  const m = s.length / 2;
  return s.length % 2 ? s[Math.floor(m)]! : (s[m - 1]! + s[m]!) / 2;
};

/** Utterance-level summary from frames (optionally only the first `maxFrames` voiced frames). */
export function summarise(frames: FrameMetrics[]) {
  const pick = (f: (x: FrameMetrics) => number | null) => median(frames.map(f).filter((v): v is number => v != null));
  const full = frames.filter((f) => f.F1 != null && f.F2 != null && f.F3 != null);
  return {
    f0: pick((f) => f.f0),
    centroid: pick((f) => f.centroid),
    envCentroid: pick((f) => f.envCentroid),
    F1: pick((f) => f.F1), F2: pick((f) => f.F2), F3: pick((f) => f.F3),
    fMean: median(full.map((f) => Math.cbrt(f.F1! * f.F2! * f.F3!))),
    dF: median(frames.filter((f) => f.F4 != null && f.F3 != null).map((f) => spacing([f.F1!, f.F2!, f.F3!, f.F4!]))),
  };
}
