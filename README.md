# voice-dsp-benchmarks

Reproducible TypeScript DSP core and evaluation benchmarks behind [Vocal Analyzer](https://vocalanalyzer.org/) — a zero-backend, client-side voice pitch and resonance tool suite.

This repository contains:
- **`src/dsp/`** — pure TypeScript YIN pitch tracking (`yin.ts`, `track.ts`, `stats.ts`, `bands.ts`) and cepstral log-envelope resonance comparison (`resonance.ts`) with zero runtime dependencies.
- **`benchmarks/f0-eval/`** — evaluation harness comparing our browser YIN tracker against **Praat** (`praat-parselmouth`) and **pYIN** (`librosa`) on **80** real read-aloud clips from LibriSpeech `dev-clean` (40 adult speakers, 20 men / 20 women).
- **`benchmarks/resonance-eval/`** — evaluation harness comparing 7 browser-feasible resonance metrics (`centroid`, `envCentroid`, `ltasTilt`, Burg LPC `F1`/`F2`/`F3`/`fMean`/`dF`, and `envShift`) under Praat `Change gender` (PSOLA) pitch-only (±4 semitones) and formant-only (±10%) manipulations, noise, shelf EQ, and telephone bandpass degradations.

## Quick Verification (No Corpus Needed)

```bash
npm install
npm run typecheck
npm test        # synthetic YIN accuracy (82–1047 Hz), envShift pitch-invariance & 8 kHz phone-band rejection
npm run synth   # synthetic 500/1500/2500/3500 Hz vowel formant check
```

## Summary of Published Results (80 LibriSpeech `dev-clean` Recordings)

### 1. Speaking Pitch (`F0`) vs. Praat & pYIN

| Configuration | Median diff vs. Praat | Within 2% of Praat | Within 5% of Praat | Worst clip |
|---|---:|---:|---:|---:|
| Initial 85 ms window | 3.2% | — | — | 18.0% |
| **Shipped 32 ms window (512 samples @ 16 kHz) + voicing hysteresis** | **0.6%** | **71 / 80** | **78 / 80** | **5.6%** |
| Reference check: Praat vs. pYIN (on the same 80 clips) | 1.0% | — | — | 7.9% |

- On the single clip where our median differed by 5.6% from Praat, it landed within **0.5%** of pYIN.
- Full write-up: [Tuning Browser Pitch Detection (YIN) to Within 0.6% of Praat on Real Speech](https://dev.to/lxhsoluto-star/tuning-browser-pitch-detection-yin-to-within-06-of-praat-on-real-speech-k45)

### 2. Resonance Candidates Under Unified 5500 Hz Ceiling

| Metric | Pitch ±4 st (formants fixed) | Formants ±10% (pitch fixed) | Formant gain | 15 dB white noise | High-shelf +6 dB |
|---|---:|---:|---:|---:|---:|
| `centroid` (0–8 kHz) | +2.5% / +0.9% | +6.5% / −7.3% | 0.94 / 0.73 | +37.1% | +14.3% |
| `envCentroid` (300–5000 Hz) | +5.7% / −6.1% | +2.3% / −4.3% | 0.33 / 0.35 | — | — |
| Burg LPC `F2` | −0.2% / −0.1% | +2.4% / −4.0% | 0.37 / 0.34 | +12.3% | +5.0% |
| Burg LPC `dF` (F1–F4 spacing) | −0.1% / 0.0% | +1.5% / −3.1% | 0.22 / 0.24 | +6.1% | +2.1% |
| **`envShift` (self-compared)** | **+0.1% / +0.3%** | **+6.4% / −5.7%** | **0.65 / 0.63** | **+1.5%** | **−0.1%** |

Key takeaways:
- `envShift` stays blind to pitch (**0.00** elasticity) and shelf EQ (**−0.1% / +0.2%** on ±6 dB high shelf), with same-speaker two-text wobble of **1.2%** median / **3.4%** p90 (`SELF_WOBBLE = 0.034`).
- Against a cross-speaker template, `envShift` AUC is only **0.605**, so it **cannot** score one person's voice as masculine or feminine — it only compares a speaker against their own saved baseline on the same device and fixed text, with a **≥ 5 s** voiced floor and a **−65 dB** high-band gate to reject resampled 8 kHz phone/Bluetooth call audio.
- Full write-up: [Measuring Voice Resonance in the Browser Without Pitch Leakage or a Backend](https://dev.to/lxhsoluto-star/measuring-voice-resonance-in-the-browser-without-pitch-leakage-or-a-backend-2gi)

## Reproducing the Full LibriSpeech Benchmarks

Requirements: `ffmpeg`, Python 3 (`praat-parselmouth`, `numpy`, `scipy`, and `librosa` for pYIN), Node.js ≥ 18, and LibriSpeech `dev-clean` (~337 MB, CC BY 4.0).

```bash
curl -LO https://www.openslr.org/resources/12/dev-clean.tar.gz
mkdir -p corpus work && tar xzf dev-clean.tar.gz -C corpus

python3 -m venv .venv
.venv/bin/pip install praat-parselmouth numpy scipy librosa

# 1. Speaking F0 vs. Praat & pYIN
.venv/bin/python benchmarks/f0-eval/praat_ref.py corpus work
.venv/bin/python benchmarks/f0-eval/pyin_ref.py work
npx vite-node benchmarks/f0-eval/compare.ts work

# 2. Resonance metrics across 19 manipulation / degradation variants
.venv/bin/python benchmarks/resonance-eval/prep.py corpus work
sh benchmarks/resonance-eval/run-all.sh work 5500
```

## Live Browser Tools Using This Code

All tools run locally in the browser as static assets with zero audio uploaded:

- [Online Voice Pitch Analyzer](https://vocalanalyzer.org/) — speaking median F0, 10th–90th percentile range, pitch movement, and band shares
- [Online Pitch Detector](https://vocalanalyzer.org/pitch-detector) — real-time note, Hz, and cent offset finder for voice and instruments (live mic or audio file)
- [Voice Hz Test](https://vocalanalyzer.org/voice-hz-test) — live frequency readout in hertz and nearest musical note
- [Vocal Range Test](https://vocalanalyzer.org/vocal-range-test) & [Voice Type Test](https://vocalanalyzer.org/voice-type-test) — 0.3 s ±60-cent hold gate, audible range playback, and six-category classical overlap ranking
- [Tone Deaf Test](https://vocalanalyzer.org/tone-deaf-test) — two-minute pitch discrimination and sing-back matching check
- [Voice Gender Test](https://vocalanalyzer.org/voice-gender-test) — non-verdict pitch distribution across typical adult ranges
- [Voice Feminization Pitch Tracker](https://vocalanalyzer.org/voice-feminization-test) & [FTM Voice Training Log](https://vocalanalyzer.org/ftm-voice-training) — target tracking, local history, neutral-band display, and `#setup=` fragment presets
- [Experimental Voice Resonance Test](https://vocalanalyzer.org/voice-resonance-test) — self-compared `envShift` against your own local baseline

## License

MIT (code in this repository). LibriSpeech `dev-clean` is licensed separately under CC BY 4.0.
