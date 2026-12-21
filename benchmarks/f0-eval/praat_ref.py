"""Pick 2 utterances per LibriSpeech dev-clean speaker, convert to 16 kHz f32 raw, Praat F0 at 16 ms hop."""
import json, os, re, subprocess, sys, glob
import parselmouth, numpy as np
root, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
sex = {}
for line in open(os.path.join(root, 'LibriSpeech/SPEAKERS.TXT')):
    if line.startswith(';'): continue
    p = [x.strip() for x in line.split('|')]
    if len(p) >= 3 and p[2] == 'dev-clean': sex[p[0]] = p[1]
items = []
for spk in sorted(sex):
    files = sorted(glob.glob(os.path.join(root, f'LibriSpeech/dev-clean/{spk}/*/*.flac')))
    # longest two, for more voiced time
    files = sorted(files, key=os.path.getsize, reverse=True)[:2]
    for f in files:
        name = os.path.basename(f)[:-5]
        raw = os.path.join(out, name + '.f32')
        subprocess.run(['ffmpeg', '-v', 'quiet', '-y', '-i', f, '-ac', '1', '-ar', '16000', '-f', 'f32le', raw], check=True)
        x = np.fromfile(raw, dtype=np.float32)
        snd = parselmouth.Sound(x.astype(np.float64), sampling_frequency=16000)
        pitch = snd.to_pitch(time_step=0.016, pitch_floor=60, pitch_ceiling=500)
        ts = pitch.xs(); f0 = pitch.selected_array['frequency']
        items.append({'name': name, 'speaker': spk, 'sex': sex[spk], 'raw': raw,
                      'seconds': len(x) / 16000, 't': ts.tolist(), 'hz': [float(v) if v > 0 else None for v in f0]})
json.dump(items, open(os.path.join(out, 'praat.json'), 'w'))
print(len(items), 'files')
