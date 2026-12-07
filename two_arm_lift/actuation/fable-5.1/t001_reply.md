HYPOTHESIS: unknown

I'm starting fresh, so first I will check whether /work/notes.md exists from an earlier session, then load the labels and both rollout files, and compare matched episodes (same seed) between training and target to see where behaviour diverges: phase timings, success rate, action differences, and observation differences early in the episode (before actions differ) which would reveal the environment change. If the first observations already differ for the same seed, the change is in the observed state (pot pose, offsets); if observations match but subsequent dynamics diverge for identical actions, the change is in the dynamics (mass, friction, gains).

```python
import os, numpy as np, pandas as pd
print(os.path.exists('/work/notes.md'))
if os.path.exists('/work/notes.md'):
    print(open('/work/notes.md').read()[:6000])
print(os.listdir('/work'))
lab = pd.read_csv('/data/rollout_labels.csv')
print(lab.head(3))
print(lab.groupby('file')['label'].value_counts())
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print(list(tr.keys()))
print(tr['obs'].shape, tg['obs'].shape, tr['phase_names'], tg['seed'])
print(NAMES, SHAPES)
print(OBS_FIELDS)
```