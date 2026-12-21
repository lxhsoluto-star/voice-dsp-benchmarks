// Sanity check on synthetic vowels with known formants (500/1500/2500/3500 Hz, ×1.15 for a "shorter tract"),
// at two pitches. A resonance metric should follow the ×1.15 and ignore the pitch.
// Usage: npx vite-node scripts/resonance-eval/synth.ts
import { analyse, summarise } from './metrics';
import { trackSamples } from '../../src/dsp/track';

const fs = 16000;
for (const [f0, scale] of [[120, 1], [220, 1], [120, 1.15], [220, 1.15]] as const) {
  const n = fs * 3;
  let x = new Float64Array(n);
  for (let t = 0; t < n; t += fs / f0) x[Math.round(t)] = 1;
  for (const F of [500, 1500, 2500, 3500].map((v) => v * scale)) {
    const r = Math.exp((-Math.PI * 80) / fs), th = (2 * Math.PI * F) / fs;
    const a1 = 2 * r * Math.cos(th), a2 = -r * r;
    const y = new Float64Array(n);
    for (let i = 0; i < n; i++) y[i] = x[i]! + a1 * (y[i - 1] ?? 0) + a2 * (y[i - 2] ?? 0);
    x = y;
  }
  let mx = 0;
  for (const v of x) mx = Math.max(mx, Math.abs(v));
  const xf = Float32Array.from(x, (v) => (0.5 * v) / mx);
  const tr = await trackSamples(xf, fs, { minHz: 60, maxHz: 500 });
  const { frames, ltasTilt } = analyse(xf, fs, tr.map((f) => f.hz), { ceiling: 5500 });
  const s = summarise(frames);
  console.log(`F0 ${f0} formants ×${scale}:`, Object.entries(s).map(([k, v]) => `${k} ${v.toFixed(0)}`).join(', '), `ltasTilt ${ltasTilt.toFixed(1)} dB`);
}
