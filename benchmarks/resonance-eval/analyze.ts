// Resonance eval, step 3: agreement with Praat, M/F separation with and without F0, stability, robustness,
// pitch-shift vs formant-shift response, minimum voiced seconds.
// Usage: npx vite-node scripts/resonance-eval/analyze.ts <work> [ceiling=5500]   (after run.ts for every variant)
//   → prints tables, writes <work>/analysis-<ceiling>.json
import { readFileSync, writeFileSync, existsSync } from 'node:fs';
import { join } from 'node:path';
import { spacing, median, envShift } from './metrics';

const work = process.argv[2]!;
const ceiling = Number(process.argv[3] ?? 5500);
const mean = (a: number[]) => a.reduce((p, q) => p + q, 0) / a.length;
let REF: number[] | null = null;
const BAND: [number, number] = [Number(process.env.ENV_LO ?? 350), Number(process.env.ENV_HI ?? 4500)];
const load = (v: string): any[] | null => {
  if (cache.has(v)) return cache.get(v)!;
  const p = join(work, `m${ceiling}-${v}.json`);
  const rows = existsSync(p) ? (JSON.parse(readFileSync(p, 'utf8')) as any[]) : null;
  if (rows && REF) for (const r of rows) r.ours.envShift = Math.exp(envShift(r.env, REF, BAND));
  cache.set(v, rows);
  return rows;
};
const cache = new Map<string, any[] | null>();
const clean = load('clean')!;
// envShift: ln scale factor vs the grand-mean envelope of all clean utterances (a corpus template, sex-blind)
REF = clean[0].env.map((_: number, i: number) => mean(clean.map((r) => r.env[i])));
for (const r of clean) r.ours.envShift = Math.exp(envShift(r.env, REF!, BAND));

/** Metric getters. `log` metrics are compared as natural-log differences (≈ relative %), others in their unit. */
interface M { id: string; get: (r: any) => number; log: boolean }
const ours = (k: string): M => ({ id: k, get: (r) => r.ours[k], log: k !== 'ltasTilt' });
const praatM = (src: 'praatFixed' | 'praatSex', k: string): M => ({ id: `${src}.${k}`, get: (r) => r[src]?.[k] ?? NaN, log: true });
const METRICS: M[] = [
  ...['centroid', 'envCentroid', 'ltasTilt', 'F1', 'F2', 'F3', 'fMean', 'dF', 'envShift'].map(ours),
  ...['F2', 'fMean', 'dF'].map((k) => praatM('praatFixed', k)),
  ...['F2', 'fMean', 'dF'].map((k) => praatM('praatSex', k)),
];
const val = (m: M, r: any) => (m.log ? Math.log(m.get(r)) : m.get(r));
const f0 = (r: any) => Math.log(r.ours.f0);
const pct = (d: number, m: M) => (m.log ? 100 * (Math.exp(d) - 1) : d);
const fmt = (v: number, d = 1) => (Number.isFinite(v) ? v.toFixed(d) : '–');
const sd = (a: number[]) => { const m = mean(a); return Math.sqrt(a.reduce((p, q) => p + (q - m) ** 2, 0) / (a.length - 1)); };

/** AUC that F scores higher than M (Mann–Whitney). */
function auc(xs: { v: number; sex: string }[]) {
  const F = xs.filter((x) => x.sex === 'F').map((x) => x.v), Mm = xs.filter((x) => x.sex === 'M').map((x) => x.v);
  let s = 0;
  for (const a of F) for (const b of Mm) s += a > b ? 1 : a === b ? 0.5 : 0;
  return s / (F.length * Mm.length);
}

// ---------- speakers ----------
const speakers = [...new Set(clean.map((r) => r.speaker))];
const bySpk = (rows: any[], spk: string) => rows.filter((r) => r.speaker === spk);
const result: any = { ceiling, metrics: {} };

// ---------- 1. agreement with Praat (clean) ----------
console.log(`\n### 1. Agreement with Praat (clean, ours at fixed ${ceiling} Hz ceiling)`);
console.log('metric | vs Praat same ceiling 5500: median / max |Δ%| | vs Praat sex ceiling (M 5000 / F 5500): median / max |Δ%|');
for (const k of ['F1', 'F2', 'F3', 'fMean', 'dF']) {
  const a = (src: string) => {
    const d = clean.map((r) => Math.abs(100 * (r.ours[k] / r[src][k] - 1))).filter(Number.isFinite);
    return [median(d), Math.max(...d)] as const;
  };
  const [fm, fx] = a('praatFixed'), [sm, sx] = a('praatSex');
  console.log(`${k} | ${fmt(fm)} / ${fmt(fx)} | ${fmt(sm)} / ${fmt(sx)}`);
  result.metrics[k] = { praatSameCeiling: { medianPct: fm, maxPct: fx }, praatSexCeiling: { medianPct: sm, maxPct: sx } };
}
for (const i of [0, 1, 2]) {
  const m = median(clean.map((r) => r.frameErr[i].medianPct)), o = median(clean.map((r) => r.frameErr[i].over20Pct));
  console.log(`per-frame F${i + 1} vs Praat sex ceiling: median of per-utterance median error ${fmt(m)}%, frames >20% off ${fmt(o)}%`);
}

// ---------- 2. elasticity to pitch, response to formants (Praat Change gender, vs resynth control) ----------
const resynth = load('resynth'), pUp = load('pitch+4'), pDn = load('pitch-4'), fUp = load('formant1.1'), fDn = load('formant0.9');
const delta = (rows: any[] | null, base: any[], m: M) =>
  rows ? rows.map((r) => { const b = base.find((q) => q.name === r.name)!; return val(m, r) - val(m, b); }).filter(Number.isFinite) : [];
const elasticity: Record<string, number> = {};
console.log('\n### 2. Pitch-shift vs formant-shift response (each vs Praat resynthesis with nothing changed)');
console.log('metric | resynth vs clean | pitch +4 st | pitch −4 st | elasticity to F0 | formant ×1.1 | formant ÷1.1 | selectivity | speed ×1.1 | speed ÷1.1 | formant gain (speed) | formant gain (Change gender)');
const sUp = load('speed1.1'), sDn = load('speed0.9');
const dF0up = median(delta(pUp, resynth!, { id: 'f0', get: (r) => r.ours.f0, log: true }));
const dF0dn = median(delta(pDn, resynth!, { id: 'f0', get: (r) => r.ours.f0, log: true }));
console.log(`(measured F0 change: +4 st → ${fmt(pct(dF0up, { log: true } as M))}%, −4 st → ${fmt(pct(dF0dn, { log: true } as M))}%)`);
for (const m of METRICS) {
  const rs = median(delta(resynth, clean, m));
  const up = median(delta(pUp, resynth!, m)), dn = median(delta(pDn, resynth!, m));
  const e = m.log ? (up - dn) / (dF0up - dF0dn) : (up - dn) / (dF0up - dF0dn); // per ln-F0 (dB per ln F0 for ltasTilt)
  elasticity[m.id] = e;
  const fu = median(delta(fUp, resynth!, m)), fd = median(delta(fDn, resynth!, m));
  // selectivity: response to a ±10% formant shift over response to a ±4 st (26%) pitch shift
  const sel = Math.abs(fu - fd) / Math.abs(up - dn);
  // gain: metric change per unit change of ln(formant scale); 1 = follows formant scaling exactly. Speed change scales F0
  // too, so its F0 leakage (elasticity × same ln factor) is subtracted. ltasTilt: dB per ln-unit.
  const su = median(delta(sUp, clean, m)), sd_ = median(delta(sDn, clean, m));
  const gainSpeed = (su - sd_) / (2 * Math.log(1.1)) - e;
  const gainCG = (fu - fd) / (2 * Math.log(1.1));
  console.log(`${m.id} | ${fmt(pct(rs, m))} | ${fmt(pct(up, m))} | ${fmt(pct(dn, m))} | ${fmt(e, 2)} | ${fmt(pct(fu, m))} | ${fmt(pct(fd, m))} | ${fmt(sel, 1)} | ${fmt(pct(su, m))} | ${fmt(pct(sd_, m))} | ${fmt(gainSpeed, 2)} | ${fmt(gainCG, 2)}`);
  result.metrics[m.id] = { ...result.metrics[m.id], resynthPct: pct(rs, m), pitchUpPct: pct(up, m), pitchDownPct: pct(dn, m), elasticity: e, formantUpPct: pct(fu, m), formantDownPct: pct(fd, m), selectivity: sel, speedUpPct: pct(su, m), speedDownPct: pct(sd_, m), gainSpeed, gainChangeGender: gainCG };
}

// ---------- 3. separation ----------
console.log('\n### 3. M/F separation over 40 speakers (speaker = mean of 2 utterances); AUC = P(F scores higher)');
const spkRows = speakers.map((s) => { const r = bySpk(clean, s); return { spk: s, sex: r[0].sex, rows: r }; });
const aucF0 = auc(spkRows.map((s) => ({ v: mean(s.rows.map(f0)), sex: s.sex })));
console.log(`F0 median alone: AUC ${fmt(aucF0, 3)}`);
console.log('metric | AUC raw | within-sex r with lnF0 | AUC after within-sex F0 slope | AUC after pitch-shift elasticity | AUC after pooled regression on F0');
for (const m of METRICS) {
  const pts = spkRows.map((s) => ({ v: mean(s.rows.map((r) => val(m, r))), x: mean(s.rows.map(f0)), sex: s.sex }));
  if (pts.some((p) => !Number.isFinite(p.v))) continue;
  const raw = auc(pts);
  // within-sex pooled slope and correlation
  let sxy = 0, sxx = 0, syy = 0;
  for (const sex of ['F', 'M']) {
    const g = pts.filter((p) => p.sex === sex), mx = mean(g.map((p) => p.x)), my = mean(g.map((p) => p.v));
    for (const p of g) { sxy += (p.x - mx) * (p.v - my); sxx += (p.x - mx) ** 2; syy += (p.v - my) ** 2; }
  }
  const bw = sxy / sxx, rw = sxy / Math.sqrt(sxx * syy);
  const aucW = auc(pts.map((p) => ({ v: p.v - bw * p.x, sex: p.sex })));
  const aucE = auc(pts.map((p) => ({ v: p.v - elasticity[m.id]! * p.x, sex: p.sex })));
  const mx = mean(pts.map((p) => p.x)), my = mean(pts.map((p) => p.v));
  const bp = pts.reduce((a, p) => a + (p.x - mx) * (p.v - my), 0) / pts.reduce((a, p) => a + (p.x - mx) ** 2, 0);
  const aucP = auc(pts.map((p) => ({ v: p.v - bp * p.x, sex: p.sex })));
  console.log(`${m.id} | ${fmt(raw, 3)} | ${fmt(rw, 2)} | ${fmt(aucW, 3)} | ${fmt(aucE, 3)} | ${fmt(aucP, 3)}`);
  Object.assign(result.metrics[m.id], { aucRaw: raw, withinSexRF0: rw, aucWithinSlope: aucW, aucElasticity: aucE, aucPooledResidual: aucP });
}

// ---------- 4. stability ----------
console.log('\n### 4. Stability: same speaker, two different utterances (LibriSpeech: different text each)');
console.log('metric | within-speaker SD | between-speaker SD (within sex) | ratio within/between | ICC | M–F mean gap');
for (const m of METRICS) {
  const pairs = spkRows.map((s) => s.rows.map((r) => val(m, r)));
  if (pairs.some((p) => p.length !== 2 || p.some((v) => !Number.isFinite(v)))) continue;
  const w = Math.sqrt(mean(pairs.map(([a, b]) => (a! - b!) ** 2 / 2)));
  const b = Math.sqrt(mean(['F', 'M'].map((sex) => sd(spkRows.filter((s) => s.sex === sex).map((s) => mean(s.rows.map((r) => val(m, r))))) ** 2)));
  const gap = mean(spkRows.filter((s) => s.sex === 'F').map((s) => mean(s.rows.map((r) => val(m, r))))) - mean(spkRows.filter((s) => s.sex === 'M').map((s) => mean(s.rows.map((r) => val(m, r)))));
  const icc = (b * b - (w * w) / 2) / (b * b + (w * w) / 2);
  console.log(`${m.id} | ${fmt(pct(w, m))} | ${fmt(pct(b, m))} | ${fmt(w / b, 2)} | ${fmt(icc, 2)} | ${fmt(pct(gap, m))}`);
  Object.assign(result.metrics[m.id], { withinPct: pct(w, m), betweenPct: pct(b, m), ratio: w / b, icc, gapPct: pct(gap, m), withinLog: w, betweenLog: b });
}

// ---------- 5. robustness ----------
console.log('\n### 5. Robustness: median signed Δ vs clean (% or dB), and median |Δ| in units of between-speaker SD');
const VAR = ['noise15', 'noise25', 'noise35', 'pink15', 'hs+6', 'hs-6', 'ls+6', 'ls-6', 'tel', 'r48', 'r441'];
console.log('metric | ' + VAR.join(' | '));
for (const m of METRICS.filter((q) => !q.id.startsWith('praat'))) {
  const cells = VAR.map((v) => {
    const d = delta(load(v), clean, m);
    if (!d.length) return '–';
    const b = result.metrics[m.id].betweenLog;
    const u = median(d.map(Math.abs)) / b;
    result.metrics[m.id][`rob_${v}`] = { medianPct: pct(median(d), m), absInBetweenSD: u };
    return `${fmt(pct(median(d), m))} (${fmt(u, 2)})`;
  });
  console.log(`${m.id} | ${cells.join(' | ')}`);
}

// ---------- 6. minimum voiced seconds ----------
console.log('\n### 6. Minimum voiced time: first N s of voiced frames vs whole utterance (clean), median |Δ%| / p90 |Δ%|');
const voicedS = clean.map((r) => r.frames.length * 0.016);
console.log(`voiced seconds per utterance: median ${fmt(median(voicedS))}, min ${fmt(Math.min(...voicedS))}`);
type Fr = (number | null)[];
const frameSummary = (frs: Fr[]) => {
  const col = (i: number) => frs.map((f) => f[i]).filter((v): v is number => v != null);
  const full = frs.filter((f) => f[3] != null && f[4] != null && f[5] != null);
  const four = frs.filter((f) => f[3] != null && f[4] != null && f[5] != null && f[6] != null);
  return {
    centroid: median(col(1)), envCentroid: median(col(2)), F2: median(col(4)),
    fMean: median(full.map((f) => Math.cbrt(f[3]! * f[4]! * f[5]!))),
    dF: median(four.map((f) => spacing([f[3]!, f[4]!, f[5]!, f[6]!]))),
  };
};
result.minSeconds = {};
for (const N of [3, 5, 10, 15]) {
  const row: string[] = [];
  for (const k of ['centroid', 'envCentroid', 'F2', 'fMean', 'dF'] as const) {
    const d: number[] = [];
    for (const r of clean) {
      const n = Math.round(N / 0.016);
      if (r.frames.length < n * 1.5) continue;
      const a = frameSummary(r.frames.slice(0, n))[k], b = frameSummary(r.frames)[k];
      d.push(Math.abs(100 * (a / b - 1)));
    }
    d.sort((p, q) => p - q);
    const p90 = d[Math.floor(0.9 * (d.length - 1))]!;
    row.push(`${k} ${fmt(median(d))}/${fmt(p90)} (n=${d.length})`);
    result.minSeconds[`${k}_${N}`] = { medianPct: median(d), p90Pct: p90, n: d.length };
  }
  console.log(`${N} s: ${row.join(', ')}`);
}

// envShift on a prefix vs the whole utterance, both against the template
{
  const row: string[] = [];
  for (const N of [3, 5, 8]) {
    const d = clean.filter((r) => r.envPrefix?.[N]).map((r) => Math.abs(100 * (Math.exp(envShift(r.envPrefix[N], REF!, BAND)) / r.ours.envShift - 1)));
    d.sort((p, q) => p - q);
    const p90 = d[Math.floor(0.9 * (d.length - 1))]!;
    row.push(`${N} s ${fmt(median(d))}/${fmt(p90)} (n=${d.length})`);
    result.minSeconds[`envShift_${N}`] = { medianPct: median(d), p90Pct: p90, n: d.length };
  }
  console.log(`envShift: ${row.join(', ')}`);
}

// ---------- 7. envShift as the product would use it: session vs the same person's own earlier session ----------
{
  const d = spkRows.map((s) => 100 * (Math.exp(envShift(s.rows[1].env, s.rows[0].env, BAND)) - 1));
  const a = d.map(Math.abs).sort((p, q) => p - q);
  console.log(`\n### 7. envShift utterance 2 vs utterance 1 of the same speaker (different text): median |Δ| ${fmt(median(a))}%, p90 ${fmt(a[Math.floor(0.9 * (a.length - 1))]!)}%`);
  result.selfPair = { medianAbsPct: median(a), p90AbsPct: a[Math.floor(0.9 * (a.length - 1))] };
  // pairwise between different speakers (first utterance each): same sex |Δ|, and F relative to M (signed)
  const same: number[] = [], fm: number[] = [];
  for (const a1 of spkRows) for (const b1 of spkRows) {
    if (a1 === b1) continue;
    const v = 100 * (Math.exp(envShift(a1.rows[0].env, b1.rows[0].env, BAND)) - 1);
    if (a1.sex === b1.sex) same.push(Math.abs(v)); else if (a1.sex === 'F') fm.push(v);
  }
  const fmS = [...fm].sort((p, q) => p - q);
  console.log(`different speakers, same sex: median |Δ| ${fmt(median(same))}%; F relative to M: median ${fmt(median(fm))}%, share > 0 ${fmt(100 * fm.filter((v) => v > 0).length / fm.length)}%, p10–p90 ${fmt(fmS[Math.floor(0.1 * fmS.length)]!)}–${fmt(fmS[Math.floor(0.9 * fmS.length)]!)}%`);
  result.pairs = { sameSexMedianAbsPct: median(same), fVsMMedianPct: median(fm), fVsMPositiveShare: fm.filter((v) => v > 0).length / fm.length };
  // the same self-pair / pairwise view for dF and fMean, for comparison
  for (const k of ['dF', 'fMean', 'F2']) {
    const selfD = spkRows.map((s) => Math.abs(100 * (s.rows[1].ours[k] / s.rows[0].ours[k] - 1))).sort((p, q) => p - q);
    const sm: number[] = [], fmk: number[] = [];
    for (const a1 of spkRows) for (const b1 of spkRows) {
      if (a1 === b1) continue;
      const v = 100 * (a1.rows[0].ours[k] / b1.rows[0].ours[k] - 1);
      if (a1.sex === b1.sex) sm.push(Math.abs(v)); else if (a1.sex === 'F') fmk.push(v);
    }
    console.log(`${k}: self pair median |Δ| ${fmt(median(selfD))}%, p90 ${fmt(selfD[Math.floor(0.9 * (selfD.length - 1))]!)}%; different speakers same sex ${fmt(median(sm))}%; F vs M median ${fmt(median(fmk))}%, share > 0 ${fmt(100 * fmk.filter((v) => v > 0).length / fmk.length)}%`);
    result.pairs[k] = { selfMedianAbsPct: median(selfD), selfP90: selfD[Math.floor(0.9 * (selfD.length - 1))], sameSexMedianAbsPct: median(sm), fVsMMedianPct: median(fmk) };
  }
}

writeFileSync(join(work, `analysis-${ceiling}.json`), JSON.stringify(result, null, 1));
