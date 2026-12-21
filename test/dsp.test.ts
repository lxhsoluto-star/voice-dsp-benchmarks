import { describe, expect, it } from 'vitest';
import { describeShift, envShift, fft, SELF_WOBBLE, takeEnvelope } from '../src/dsp/resonance';
import { trackSamples, WINDOW } from '../src/dsp/track';
import { detectPitch } from '../src/dsp/yin';

const SPEECH = { minHz: 60, maxHz: 500 };
const SING = { minHz: 60, maxHz: 1100 };

function tone(hz: number, rate: number, seconds: number, { noise = 0, amp = 0.3 } = {}): Float32Array {
  const out = new Float32Array(Math.round(rate * seconds));
  let seed = 7;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647) * 2 - 1;
  for (let i = 0; i < out.length; i++) {
    const t = i / rate;
    let s = 0;
    for (let h = 1; h <= 6; h++) s += Math.sin(2 * Math.PI * hz * h * t) / h;
    out[i] = amp * 0.5 * s + noise * rnd();
  }
  return out;
}

function vowel(f0: number, scale: number, rate = 16000, seconds = 6): Float32Array {
  const n = rate * seconds;
  let x = new Float64Array(n);
  let ph = 0;
  for (let i = 0; i < n; i++) {
    ph += (f0 * (1 + 0.02 * Math.sin((2 * Math.PI * 4 * i) / rate))) / rate;
    if (ph >= 1) {
      ph -= 1;
      x[i] = 1;
    }
  }
  for (const F of [500, 1500, 2500, 3500].map((v) => v * scale)) {
    const r = Math.exp((-Math.PI * 80) / rate);
    const a1 = 2 * r * Math.cos((2 * Math.PI * F) / rate);
    const y = new Float64Array(n);
    for (let i = 0; i < n; i++) y[i] = x[i]! + a1 * (y[i - 1] ?? 0) - r * r * (y[i - 2] ?? 0);
    x = y;
  }
  x = x.map((v, i) => v - (i ? x[i - 1]! : 0));
  let mx = 0;
  for (const v of x) mx = Math.max(mx, Math.abs(v));
  return Float32Array.from(x, (v) => (0.5 * v) / mx);
}

describe('YIN pitch detector', () => {
  for (const hz of [82, 110, 147.5, 196, 261.6, 440, 1046.5]) {
    it(`detects ${hz} Hz within 1%`, () => {
      const p = detectPitch(tone(hz, 16000, 0.1).subarray(0, WINDOW), 16000, SING);
      expect(p).not.toBeNull();
      expect(Math.abs(p!.hz - hz) / hz).toBeLessThan(0.01);
    });
  }
});

describe('envShift self-compared resonance', () => {
  const envOf = async (f0: number, scale: number, rate = 16000) => {
    const x = vowel(f0, scale, rate);
    return takeEnvelope(x, rate, await trackSamples(x, rate, SPEECH));
  };
  const pctBetween = (a: { env: number[] }, b: { env: number[] }) => describeShift(envShift(a.env, b.env)).pct;

  it('tracks ±10% formant shifts and stays blind to pitch (120 → 200 Hz)', async () => {
    const base = (await envOf(120, 1))!;
    expect(pctBetween((await envOf(120, 1.1))!, base)).toBeCloseTo(10, 0);
    expect(pctBetween((await envOf(120, 1 / 1.1))!, base)).toBeCloseTo(-9.1, 0);

    const pitchOnly = describeShift(envShift((await envOf(200, 1))!.env, base.env));
    expect(Math.abs(pitchOnly.pct)).toBeLessThan(1);
    expect(pitchOnly.word).toBe('same');
  });

  it('rejects 8 kHz phone audio even after resampling to 48 kHz', async () => {
    const x = vowel(120, 1, 48000, 4);
    let n = 1;
    while (n < x.length) n <<= 1;
    const re = new Float64Array(n), im = new Float64Array(n);
    re.set(x);
    fft(re, im);
    const cut = Math.floor((4000 / 48000) * n);
    for (let k = cut; k <= n - cut; k++) re[k] = im[k] = 0;
    for (let k = 0; k < n; k++) im[k] = -im[k]!;
    fft(re, im);
    const phone = Float32Array.from(x, (_, i) => re[i]! / n);
    expect(takeEnvelope(x, 48000, await trackSamples(x, 48000, SPEECH))).not.toBeNull();
    expect(takeEnvelope(phone, 48000, await trackSamples(phone, 48000, SPEECH))).toBeNull();
    expect(SELF_WOBBLE).toBe(0.034);
  });
});
