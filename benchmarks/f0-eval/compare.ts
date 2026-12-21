// Run the site's own trackSamples on each file and compare with a reference track.
// Usage: vite-node compare.ts <dir> [praat.json | pyin.json] [<rawDir> <rate>]
// rawDir/rate: the same files resampled (ffmpeg -f f32le -ar 16000 -i x.f32 -ar 48000 -f f32le out/x.f32) to test decimate.
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { trackSamples } from '../../src/dsp/track';
import { summarize } from '../../src/dsp/stats';
const dir = process.argv[2]!;
const ref = process.argv[3] ?? 'praat.json';
const rawDir = process.argv[4] ?? dir;
const rate = Number(process.argv[5] ?? 16000);
const items = JSON.parse(readFileSync(join(dir, ref), 'utf8'));
const med = (a: number[]) => { const s = [...a].sort((x, y) => x - y); return s[Math.floor(s.length / 2)]!; };
const rows: any[] = [];
const sharedDiffs: number[] = [];
let both = 0, gross = 0, octave = 0, vBoth = 0, vOnlyUs = 0, vOnlyPraat = 0, nFrames = 0;
for (const it of items) {
  const buf = readFileSync(join(rawDir, it.name + '.f32'));
  const x = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
  const frames = await trackSamples(x, rate, { minHz: 60, maxHz: 500 });
  const ours = summarize(frames);
  const pv = (it.hz as (number | null)[]).filter((v): v is number => v != null);
  // frame alignment: nearest Praat frame for each of ours
  const pt: number[] = it.t;
  const ob: number[] = [], pb: number[] = [];
  for (const f of frames) {
    let j = Math.round((f.t - pt[0]!) / 0.016); if (j < 0 || j >= pt.length) continue;
    const p = it.hz[j] as number | null; nFrames++;
    if (f.hz != null && p != null) {
      both++; vBoth++; ob.push(f.hz); pb.push(p);
      const r = f.hz / p;
      if (Math.abs(r - 1) > 0.2) { gross++; if (Math.abs(r - 2) < 0.2 || Math.abs(r - 0.5) < 0.1) octave++; }
    } else if (f.hz != null) vOnlyUs++; else if (p != null) vOnlyPraat++;
  }
  const pm = med(pv);
  if (ob.length) sharedDiffs.push(Math.abs(100 * (med(ob) - med(pb)) / med(pb)));
  rows.push({ name: it.name, sex: it.sex, seconds: +it.seconds.toFixed(1), praatMedian: +pm.toFixed(1), ourMedian: ours ? +ours.median.toFixed(1) : null, diffPct: ours ? +(100 * (ours.median - pm) / pm).toFixed(2) : null });
}
const d = rows.filter((r) => r.diffPct != null).map((r) => Math.abs(r.diffPct));
const summary = {
  files: rows.length, speakers: new Set(items.map((i: any) => i.speaker)).size,
  medianAbsMedianDiffPct: +med(d).toFixed(2), maxAbsMedianDiffPct: +Math.max(...d).toFixed(2),
  within2pct: d.filter((v) => v <= 2).length, within5pct: d.filter((v) => v <= 5).length,
  sharedFramesMedianDiffPct: +med(sharedDiffs).toFixed(2),
  frameGrossErrorPct: +(100 * gross / both).toFixed(2), frameOctaveErrorPct: +(100 * octave / both).toFixed(2),
  framesBothVoiced: both, onlyOursVoiced: vOnlyUs, onlyPraatVoiced: vOnlyPraat,
  bySex: ['F', 'M'].map((s) => { const v = rows.filter((r) => r.sex === s && r.diffPct != null).map((r) => Math.abs(r.diffPct)); return { sex: s, n: v.length, medianAbsDiffPct: +med(v).toFixed(2), max: +Math.max(...v).toFixed(2) }; }),
};
writeFileSync(join(dir, ref.replace('.json', '') + '-result.json'), JSON.stringify({ summary, rows }, null, 1));
console.log(JSON.stringify(summary, null, 1));
console.log(rows.sort((a, b) => Math.abs(b.diffPct) - Math.abs(a.diffPct)).slice(0, 6));
