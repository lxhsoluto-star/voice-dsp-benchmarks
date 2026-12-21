// Pitch-movement and low-F0 distribution on the eval utterances, with the site's own trackSamples + summarize
// (speech-page options: 60–500 Hz). For page wording, not resonance.
// Usage: npx vite-node scripts/resonance-eval/pitchstats.ts <dir with <name>.f32 at 16 kHz> <meta.json | praat.json>
//   meta.json from prep.py, or scripts/f0-eval's praat.json (then also reports Praat's own share below 70 Hz).
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { trackSamples } from '../../src/dsp/track';
import { summarize, percentile } from '../../src/dsp/stats';

const dir = process.argv[2]!;
const metaPath = process.argv[3]!;
const raw = JSON.parse(readFileSync(metaPath, 'utf8'));
const items: { name: string; sex: string; hz?: (number | null)[] }[] = Array.isArray(raw) ? raw : raw.items;

const rows: { sex: string; st: number; below70: number; praatBelow70: number | null; median: number }[] = [];
for (const it of items) {
  const buf = readFileSync(join(dir, it.name + '.f32'));
  const x = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
  const frames = await trackSamples(x, 16000, { minHz: 60, maxHz: 500 });
  const s = summarize(frames)!;
  const v = frames.map((f) => f.hz).filter((h): h is number => h != null);
  const pv = it.hz?.filter((h): h is number => h != null);
  rows.push({
    sex: it.sex,
    st: 12 * Math.log2(s.p90 / s.p10),
    below70: v.filter((h) => h < 70).length / v.length,
    praatBelow70: pv ? pv.filter((h) => h < 70).length / pv.length : null,
    median: s.median,
  });
}
const dist = (a: number[], d = 1) => {
  const s = [...a].sort((p, q) => p - q);
  const f = (p: number) => +percentile(s, p).toFixed(d);
  return { n: s.length, min: f(0), p10: f(0.1), p25: f(0.25), median: f(0.5), p75: f(0.75), p90: f(0.9), max: f(1) };
};
const pct = (a: number[]) => {
  const s = [...a].sort((p, q) => p - q).map((v) => v * 100);
  return { medianPct: +percentile(s, 0.5).toFixed(2), maxPct: +Math.max(...s).toFixed(2), filesOver1Pct: s.filter((v) => v > 1).length };
};
for (const sex of ['all', 'F', 'M']) {
  const r = rows.filter((x) => sex === 'all' || x.sex === sex);
  console.log(`\n== ${sex} (${r.length} files)`);
  console.log('movement semitones 12·log2(p90/p10):', dist(r.map((x) => x.st)));
  console.log('share of voiced frames < 70 Hz (ours):', pct(r.map((x) => x.below70)));
  if (r[0]?.praatBelow70 != null) console.log('share < 70 Hz (Praat 60–500 Hz):', pct(r.map((x) => x.praatBelow70!)));
}
