/**
 * Whole-recording pitch track: uploaded files, and the full take after a live recording stops (audio/source.ts keeps
 * the samples in memory for that — they never leave the page). Live display uses the same window, threshold and gate.
 */
import { ANALYSIS_RATE, decimate, detectPitchPair, medianSmooth, rms, type PitchOptions } from './yin';
import type { Frame } from './stats';

/**
 * 32 ms at 16 kHz (shared with the live mic path). Lags reach half the window, so the floor is ~62.5 Hz — below C2
 * and the lowest speaking voices. Was 85 ms: against Praat on read speech, the long window lost periodicity wherever
 * pitch moved (falling phrase endings), dropped those frames and biased the median high (+3.2% → +1.1%, scripts/f0-eval).
 */
export const WINDOW = 512;
/** Lowest pitch the window can hold (longest lag = half the window): 62.5 Hz. Vocal fry often sits below it. */
export const PITCH_FLOOR_HZ = ANALYSIS_RATE / (WINDOW / 2);
/** 16 ms between frames. */
export const HOP = 256;

/**
 * Voicing with hysteresis: a frame passing YIN at the usual threshold is voiced; a frame passing only `loose` is voiced
 * when it continues a voiced neighbour within `linkCents`. Recovers weak phrase endings without the octave slips a
 * globally looser threshold lets in. Silence gate is relative to the loudest frame, so it means the same on a quiet
 * phone mic and a hot studio file. Numbers tuned with scripts/f0-eval (docs/DATA.md).
 */
export interface Tuning {
  loose: number;
  linkCents: number;
  /** Silence gate = max(floor, rel × loudest frame RMS). */
  gateRel: number;
  gateFloor: number;
}
export const TUNING: Tuning = { loose: 0.4, linkCents: 150, gateRel: 0.03, gateFloor: 0.002 };

export const cents = (a: number, b: number) => Math.abs(1200 * Math.log2(a / b));

/** Silence gate for a set of frame levels. */
export const gateFor = (peakRms: number, t: Tuning = TUNING) => Math.max(t.gateFloor, t.gateRel * peakRms);

/** Grows strict-voiced runs into neighbouring loose-only frames of similar pitch, both directions. */
export function linkVoicing(strict: (number | null)[], loose: (number | null)[], linkCents = TUNING.linkCents): (number | null)[] {
  const out = [...strict];
  for (let k = 1; k < out.length; k++)
    if (out[k] == null && loose[k] != null && out[k - 1] != null && cents(loose[k]!, out[k - 1]!) <= linkCents) out[k] = loose[k]!;
  for (let k = out.length - 2; k >= 0; k--)
    if (out[k] == null && loose[k] != null && out[k + 1] != null && cents(loose[k]!, out[k + 1]!) <= linkCents) out[k] = loose[k]!;
  return out;
}

/**
 * Yields to the caller every `chunk` frames so a long file can report progress and keep the page responsive.
 * Returns smoothed frames; `t` is seconds from the start of the file.
 */
export async function trackSamples(
  input: Float32Array,
  sampleRate: number,
  opts: PitchOptions,
  onProgress?: (done: number) => Promise<void> | void,
  chunk = 400,
  tuning: Tuning = TUNING,
): Promise<Frame[]> {
  const { data, rate } = decimate(input, sampleRate);
  const total = Math.max(0, Math.floor((data.length - WINDOW) / HOP) + 1);
  let peak = 0;
  for (let k = 0; k < total; k++) peak = Math.max(peak, rms(data.subarray(k * HOP, k * HOP + WINDOW)));
  const o = { ...opts, minRms: opts.minRms ?? gateFor(peak, tuning) };
  const strict: (number | null)[] = [];
  const loose: (number | null)[] = [];
  const times: number[] = [];
  for (let k = 0; k < total; k++) {
    const start = k * HOP;
    const p = detectPitchPair(data.subarray(start, start + WINDOW), rate, o, tuning.loose);
    strict.push(p.strict?.hz ?? null);
    loose.push(p.loose?.hz ?? null);
    times.push((start + WINDOW / 2) / rate);
    if (onProgress && k % chunk === chunk - 1) await onProgress((k + 1) / total);
  }
  const smooth = medianSmooth(linkVoicing(strict, loose, tuning.linkCents));
  return smooth.map((hz, i) => ({ t: times[i]!, hz }));
}
