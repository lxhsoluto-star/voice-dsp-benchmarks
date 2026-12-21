"""Resonance eval, step 1: same 80 LibriSpeech dev-clean utterances as scripts/f0-eval (2 longest per speaker),
16 kHz f32 copies + degraded / manipulated variants + Praat Burg formant reference.

Usage: <venv>/bin/python -I prep.py <corpus> <work>
  <corpus>/LibriSpeech/{SPEAKERS.TXT,dev-clean/}  (CC BY 4.0, never in the repo)
  <work>/<variant>/<name>.f32   variants: clean noise15 pink15 hs+6 hs-6 ls+6 ls-6 tel r48 r441
                                          resynth pitch+4 pitch-4 formant1.1 formant0.9
  <work>/meta.json              {items: [{name, speaker, sex, seconds}], rates: {variant: Hz}}
  <work>/praat-<variant>.json   Praat Burg F1..F4 sampled at the site's frame centres (16 ms hop, 32 ms window)
Needs: praat-parselmouth, numpy, scipy (filters only), ffmpeg on PATH.
"""
import glob, json, os, subprocess, sys
import numpy as np, parselmouth
from parselmouth.praat import call
from scipy.signal import butter, lfilter, sosfilt

root, out = sys.argv[1], sys.argv[2]
SR = 16000
rng = np.random.default_rng(1)

sex = {}
for line in open(os.path.join(root, 'LibriSpeech/SPEAKERS.TXT')):
    if line.startswith(';'): continue
    p = [x.strip() for x in line.split('|')]
    if len(p) >= 3 and p[2] == 'dev-clean': sex[p[0]] = p[1]


def save(variant, name, x):
    d = os.path.join(out, variant); os.makedirs(d, exist_ok=True)
    np.asarray(x, dtype=np.float32).tofile(os.path.join(d, name + '.f32'))


def shelf(x, f0, gain_db, high):
    """RBJ cookbook shelving biquad, S = 1."""
    A = 10 ** (gain_db / 40); w = 2 * np.pi * f0 / SR; c, s = np.cos(w), np.sin(w)
    al = s / 2 * np.sqrt(2); sq = 2 * np.sqrt(A) * al
    if high:
        b = [A * ((A + 1) + (A - 1) * c + sq), -2 * A * ((A - 1) + (A + 1) * c), A * ((A + 1) + (A - 1) * c - sq)]
        a = [(A + 1) - (A - 1) * c + sq, 2 * ((A - 1) - (A + 1) * c), (A + 1) - (A - 1) * c - sq]
    else:
        b = [A * ((A + 1) - (A - 1) * c + sq), 2 * A * ((A - 1) - (A + 1) * c), A * ((A + 1) - (A - 1) * c - sq)]
        a = [(A + 1) + (A - 1) * c + sq, -2 * ((A - 1) + (A + 1) * c), (A + 1) + (A - 1) * c - sq]
    return lfilter(b, a, x)


def noise(x, snr_db, pink):
    """Stationary noise at snr_db below the whole-file RMS (same style as the −15 dB check in DATA.md)."""
    n = rng.standard_normal(len(x))
    if pink:
        F = np.fft.rfft(n); f = np.arange(len(F), dtype=float); f[0] = 1; n = np.fft.irfft(F / np.sqrt(f), len(n))
    r = np.sqrt(np.mean(x ** 2)); n *= r / np.sqrt(np.mean(n ** 2)) * 10 ** (-snr_db / 20)
    return x + n


def resample_ffmpeg(src, rate, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    subprocess.run(['ffmpeg', '-v', 'quiet', '-y', '-f', 'f32le', '-ar', '16000', '-ac', '1', '-i', src,
                    '-ar', str(rate), '-f', 'f32le', dst], check=True)


def change_gender(x, formant_ratio, pitch_factor):
    """Praat 'Change gender' (PSOLA). pitch_factor 1 keeps the pitch; formant_ratio 1 keeps the formants."""
    snd = parselmouth.Sound(x.astype(np.float64), sampling_frequency=SR)
    med = call(snd.to_pitch(time_step=0.01, pitch_floor=60, pitch_ceiling=500), 'Get quantile', 0, 0, 0.5, 'Hertz')
    y = call(snd, 'Change gender', 60, 500, formant_ratio, 0 if pitch_factor == 1 else med * pitch_factor, 1, 1)
    y = y.values[0]
    if len(y) < len(x): y = np.pad(y, (0, len(x) - len(y)))
    return y[:len(x)]


def praat_formants(x, ceiling, n):
    snd = parselmouth.Sound(x.astype(np.float64), sampling_frequency=SR)
    fm = snd.to_formant_burg(time_step=0.005, max_number_of_formants=5, maximum_formant=ceiling,
                             window_length=0.025, pre_emphasis_from=50)
    ts = [(k * 256 + 256) / SR for k in range(n)]
    res = []
    for i in (1, 2, 3, 4):
        row = []
        for t in ts:
            v = fm.get_value_at_time(i, t)
            row.append(round(float(v), 1) if np.isfinite(v) else None)
        res.append(row)
    return res


VARIANTS = ['clean', 'noise15', 'pink15', 'hs+6', 'hs-6', 'ls+6', 'ls-6', 'tel',
            'resynth', 'pitch+4', 'pitch-4', 'formant1.1', 'formant0.9']
PRAAT_ON = ['clean', 'resynth', 'pitch+4', 'pitch-4', 'formant1.1', 'formant0.9']
tel_sos = butter(4, [300, 3400], btype='bandpass', fs=SR, output='sos')
meta = []
praat = {v: [] for v in PRAAT_ON}
for spk in sorted(sex):
    files = sorted(glob.glob(os.path.join(root, f'LibriSpeech/dev-clean/{spk}/*/*.flac')))
    files = sorted(files, key=os.path.getsize, reverse=True)[:2]
    for f in files:
        name = os.path.basename(f)[:-5]
        os.makedirs(os.path.join(out, 'clean'), exist_ok=True)
        raw = os.path.join(out, 'clean', name + '.f32')
        subprocess.run(['ffmpeg', '-v', 'quiet', '-y', '-i', f, '-ac', '1', '-ar', '16000', '-f', 'f32le', raw], check=True)
        x = np.fromfile(raw, dtype=np.float32).astype(np.float64)
        v = {
            'noise15': noise(x, 15, False), 'pink15': noise(x, 15, True),
            'hs+6': shelf(x, 2000, 6, True), 'hs-6': shelf(x, 2000, -6, True),
            'ls+6': shelf(x, 300, 6, False), 'ls-6': shelf(x, 300, -6, False),
            'tel': sosfilt(tel_sos, x),
            'resynth': change_gender(x, 1.0, 1),
            'pitch+4': change_gender(x, 1.0, 2 ** (4 / 12)), 'pitch-4': change_gender(x, 1.0, 2 ** (-4 / 12)),
            'formant1.1': change_gender(x, 1.1, 1), 'formant0.9': change_gender(x, 1 / 1.1, 1),
        }
        for k, y in v.items():
            pk = np.max(np.abs(y)); save(k, name, y / pk * 0.9 if pk > 0.99 else y)
        resample_ffmpeg(raw, 48000, os.path.join(out, 'r48', name + '.f32'))
        resample_ffmpeg(raw, 44100, os.path.join(out, 'r441', name + '.f32'))
        n = max(0, (len(x) - 512) // 256 + 1)
        for k in PRAAT_ON:
            y = x if k == 'clean' else np.fromfile(os.path.join(out, k, name + '.f32'), dtype=np.float32).astype(np.float64)
            praat[k].append({'name': name,
                             'sexCeiling': praat_formants(y, 5000 if sex[spk] == 'M' else 5500, n),
                             'fixed5500': praat_formants(y, 5500, n)})
        meta.append({'name': name, 'speaker': spk, 'sex': sex[spk], 'seconds': len(x) / SR})
        print(name, sex[spk], round(len(x) / SR, 1), flush=True)
rates = {v: 16000 for v in VARIANTS}
rates.update({'r48': 48000, 'r441': 44100})
json.dump({'items': meta, 'rates': rates}, open(os.path.join(out, 'meta.json'), 'w'))
for k in PRAAT_ON: json.dump(praat[k], open(os.path.join(out, f'praat-{k}.json'), 'w'))
print(len(meta), 'files')
