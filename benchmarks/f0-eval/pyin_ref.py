"""Second reference: librosa.pyin on the same files praat_ref.py picked (so we tune toward agreement, not toward Praat).
Usage: <venv>/bin/python -I pyin_ref.py <work>   →  <work>/pyin.json (same shape as praat.json)."""
import json, os, sys
import librosa, numpy as np
work = sys.argv[1]
items = json.load(open(os.path.join(work, 'praat.json')))
out = []
for it in items:
    x = np.fromfile(os.path.join(work, it['name'] + '.f32'), dtype=np.float32)
    f0, voiced, _ = librosa.pyin(x, fmin=60, fmax=500, sr=16000, frame_length=1024, hop_length=256, center=True)
    t = librosa.times_like(f0, sr=16000, hop_length=256)
    out.append({**{k: it[k] for k in ('name', 'speaker', 'sex', 'seconds')}, 't': t.tolist(),
                'hz': [float(v) if ok and np.isfinite(v) else None for v, ok in zip(f0, voiced)]})
json.dump(out, open(os.path.join(work, 'pyin.json'), 'w'))
print(len(out), 'files')
