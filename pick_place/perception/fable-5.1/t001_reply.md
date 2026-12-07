HYPOTHESIS: unknown

This is the start of the session (or a restart), so I first check whether /work/notes.md already exists with prior findings, then load the data files and compare the matched training/target episodes (same seeds) to see where the target behaviour diverges. I'll look at labels, phase first-steps, and the per-episode success in both files. The outcome that would help form a hypothesis is a systematic difference in some observation field (e.g. carton pose, eef pose, joint response) between matched episodes, especially early in the episode before the policy's actions differ much.

```python
import os, numpy as np, pandas as pd
print(os.path.exists('/work/notes.md'))
if os.path.exists('/work/notes.md'):
    print(open('/work/notes.md').read()[:6000])
print(os.listdir('/work'))
print(NAMES, SHAPES)
print(OBS_FIELDS)
print({k:(np.array(v).shape if hasattr(v,'__len__') else v) for k,v in NORM.items()})
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print(tr.files)
print(tr['obs'].shape, tg['obs'].shape)
print(tr['phase_names'], tg['phase_names'])
lab = pd.read_csv('/data/rollout_labels.csv')
print(lab.head())
print(lab.groupby('file')['label'].value_counts())
```