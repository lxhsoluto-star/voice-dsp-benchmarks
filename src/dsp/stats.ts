/** Session summaries from a pitch track. Pure; the same numbers drive the result panel, the share text and the tests. */
import { bandOf, type BandId } from './bands';

/** One analysis frame: time in seconds from the start, F0 or null (silence / unvoiced). */
export interface Frame {
  t: number;
  hz: number | null;
}

export interface SpeechSummary {
  /** Seconds of voiced sound (frames with a pitch × frame spacing). */
  voicedSeconds: number;
  median: number;
  mean: number;
  /** 10th–90th percentile: the range you actually speak in, without the odd squeak or creak. */
  p10: number;
  p90: number;
  /** Share of voiced time in each band, 0–1, summing to 1. */
  share: Record<BandId, number>;
}

export function percentile(sorted: number[], p: number): number {
  if (!sorted.length) return NaN;
  const i = (sorted.length - 1) * p;
  const lo = Math.floor(i);
  const hi = Math.ceil(i);
  return sorted[lo]! + (sorted[hi]! - sorted[lo]!) * (i - lo);
}

/** Average spacing between frames; 0 for fewer than two frames. */
export function frameStep(frames: Frame[]): number {
  if (frames.length < 2) return 0;
  return (frames[frames.length - 1]!.t - frames[0]!.t) / (frames.length - 1);
}

export function summarize(frames: Frame[]): SpeechSummary | null {
  const hz = frames.map((f) => f.hz).filter((x): x is number => x !== null);
  if (!hz.length) return null;
  const sorted = [...hz].sort((a, b) => a - b);
  const share: Record<BandId, number> = { low: 0, mid: 0, high: 0 };
  for (const x of hz) share[bandOf(x)]++;
  for (const k of Object.keys(share) as BandId[]) share[k] /= hz.length;
  return {
    voicedSeconds: hz.length * frameStep(frames),
    median: percentile(sorted, 0.5),
    mean: hz.reduce((a, b) => a + b, 0) / hz.length,
    p10: percentile(sorted, 0.1),
    p90: percentile(sorted, 0.9),
    share,
  };
}

/** Share (0–1) of voiced frames at or above `target` Hz (direction 'up') or at or below it ('down'). */
export function shareOnTarget(frames: Frame[], target: number, direction: 'up' | 'down'): number {
  let n = 0;
  let hit = 0;
  for (const f of frames) {
    if (f.hz === null) continue;
    n++;
    if (direction === 'up' ? f.hz >= target : f.hz <= target) hit++;
  }
  return n ? hit / n : 0;
}

/** Pitch movement in semitones, 12·log2(p90/p10): semitones rather than Hz, so low and high voices compare fairly. */
export const movementSemitones = (s: Pick<SpeechSummary, 'p10' | 'p90'>) => 12 * Math.log2(s.p90 / s.p10);

/**
 * Middle half (25th–75th percentile) of pitch movement over the 80 LibriSpeech readings of the accuracy check
 * (scripts/resonance-eval/pitchstats.ts, docs/DATA.md). Audiobook reading, so likely livelier than everyday talk.
 */
export const MOVEMENT_TYPICAL = { low: 6.1, high: 9.3, files: 80 } as const;

export function movementWord(semitones: number): string {
  return semitones < MOVEMENT_TYPICAL.low
    ? 'flatter than most readers in our tests'
    : semitones > MOVEMENT_TYPICAL.high
      ? 'more movement than most readers in our tests'
      : 'similar to most readers in our tests';
}

/** Enough voiced sound for the median to mean something. */
export const MIN_VOICED_SECONDS = 3;
