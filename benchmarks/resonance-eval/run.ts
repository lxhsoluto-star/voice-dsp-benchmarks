// Resonance eval, step 2: per-utterance metrics for one variant, voiced frames from the site's own trackSamples.
// Usage: npx vite-node scripts/resonance-eval/run.ts <work> <variant> [ceiling=5500]
//   → <work>/m<ceiling>-<variant>.json  (clean also writes per-frame values + Praat per-frame comparison)
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { trackSamples } from '../../src/dsp/track';
import { analyse, summarise, resample, type FrameMetrics } from './metrics';

const work = process.argv[2]!;
const variant = process.argv[3]!;
const ceiling = Number(process.argv[4] ?? 5500);
const meta = JSON.parse(readFileSync(join(work, 'meta.json'), 'utf8'));
// speed1.1 / speed0.9: the clean file played 10% faster / slower (every frequency — F0 and formants — ×1.1 or ÷1.1),
// made here by resampling, so the expected response of a resonance metric is exactly ±ln 1.1 plus its F0 leakage.
const speed = variant.startsWith('speed') ? (variant === 'speed1.1' ? 1.1 : 1 / 1.1) : 1;
// noise25 / noise35: white noise 25 / 35 dB below the whole-file RMS, added here (seeded) to find a usable SNR floor.
const noiseDb = variant.startsWith('noise') && variant !== 'noise15' ? Number(variant.slice(5)) : null;
const derived = speed !== 1 || noiseDb != null;
const rate: number = derived ? 16000 : meta.rates[variant];
let seed = 12345;
const rnd = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) + 0.5) / 2147483648;
const gauss = () => Math.sqrt(-2 * Math.log(rnd())) * Math.cos(2 * Math.PI * rnd());
const praatPath = join(work, `praat-${variant}.json`);
const praat: any[] | null = existsSync(praatPath) ? JSON.parse(readFileSync(praatPath, 'utf8')) : null;

const out: any[] = [];
let ms = 0, voicedSec = 0;
for (const it of meta.items) {
  const buf = readFileSync(join(work, derived ? 'clean' : variant, it.name + '.f32'));
  let x = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
  if (speed !== 1) x = Float32Array.from(resample(x, 16000 * speed, 16000));
  if (noiseDb != null) {
    let e = 0;
    for (const v of x) e += v * v;
    const g = Math.sqrt(e / x.length) * 10 ** (-noiseDb / 20);
    x = Float32Array.from(x, (v) => v + g * gauss());
  }
  const track = await trackSamples(x, rate, { minHz: 60, maxHz: 500 });
  const t0 = performance.now();
  const { frames, ltasTilt, env, envPrefix } = analyse(x, rate, track.map((f) => f.hz), { ceiling });
  ms += performance.now() - t0;
  voicedSec += frames.length * 0.016;
  const row: any = { name: it.name, speaker: it.speaker, sex: it.sex, ours: { ...summarise(frames), ltasTilt }, env: Array.from(env, (v) => +v.toFixed(2)), envPrefix };
  const p = praat?.find((q) => q.name === it.name);
  if (p) {
    const k = (t: number) => Math.round((t * 16000 - 256) / 256);
    const asFrames = (key: 'fixed5500' | 'sexCeiling'): FrameMetrics[] =>
      frames.map((f) => {
        const j = k(f.t);
        const g = (i: number) => (p[key][i][j] as number | null) ?? null;
        return { ...f, F1: g(0), F2: g(1), F3: g(2), F4: g(3) };
      });
    const pf = asFrames('fixed5500'), ps = asFrames('sexCeiling');
    row.praatFixed = summarise(pf);
    row.praatSex = summarise(ps);
    if (variant === 'clean') {
      // per-frame relative error of ours vs Praat (sex-appropriate ceiling = textbook reference), frames where both have Fi
      row.frameErr = [1, 2, 3].map((i) => {
        const key = `F${i}` as 'F1' | 'F2' | 'F3';
        const e: number[] = [];
        frames.forEach((f, n) => { const a = f[key], b = ps[n]![key]; if (a != null && b != null) e.push(Math.abs(a / b - 1)); });
        e.sort((p1, p2) => p1 - p2);
        return { medianPct: 100 * (e[Math.floor(e.length / 2)] ?? NaN), over20Pct: (100 * e.filter((v) => v > 0.2).length) / e.length };
      });
      row.frames = frames.map((f) => [f.f0, f.centroid, f.envCentroid, f.F1, f.F2, f.F3, f.F4].map((v) => (v == null ? null : +v.toFixed(1))));
    }
  }
  out.push(row);
}
writeFileSync(join(work, `m${ceiling}-${variant}.json`), JSON.stringify(out));
console.log(variant, `${out.length} files, metric cost ${(ms / voicedSec).toFixed(1)} ms per voiced second (excl. trackSamples)`);
