/**
 * The site's single source for speaking-pitch reference ranges. Every page, chart and FAQ answer reads these;
 * sources and caveats in docs/DATA.md. Changing a number here means re-reading every page that quotes it.
 */

/** Commonly cited adult speaking-F0 ranges (Baken 1987, via voice-science textbooks). They overlap on purpose. */
export const TYPICAL = {
  male: { low: 85, high: 180 },
  female: { low: 165, high: 255 },
} as const;

/**
 * Three non-overlapping bins for the distribution bar. The 155–185 Hz middle is the gender-ambiguous zone as voice
 * training resources commonly describe it — a convention, not a measured boundary (DATA.md).
 */
export const ANDRO_LOW = 155;
export const ANDRO_HIGH = 185;

export type BandId = 'low' | 'mid' | 'high';

export const BANDS: readonly { id: BandId; label: string; short: string; range: string }[] = [
  { id: 'low', label: 'Typically male range', short: 'Male-typical', range: `below ${ANDRO_LOW} Hz` },
  { id: 'mid', label: 'Gender-ambiguous range', short: 'Ambiguous', range: `${ANDRO_LOW}–${ANDRO_HIGH} Hz` },
  { id: 'high', label: 'Typically female range', short: 'Female-typical', range: `above ${ANDRO_HIGH} Hz` },
];

export function bandOf(hz: number): BandId {
  return hz < ANDRO_LOW ? 'low' : hz <= ANDRO_HIGH ? 'mid' : 'high';
}

/** Chart / meter span for speech (log scale between these). */
export const SPEECH_MIN = 60;
export const SPEECH_MAX = 400;
