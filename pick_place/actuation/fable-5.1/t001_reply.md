HYPOTHESIS: unknown

I have not looked at any data yet. The first step is to load both rollout files, check the overall success and phase statistics in training vs target, and compare the matched episodes (i = 0..19) step by step to see where behaviour first diverges (observations vs actions). If the observations diverge before the actions do, the environment change acts on the state (dynamics/object properties); if the actions diverge first with identical observations, something else is going on. I will also check /work/notes.md in case this is a restart.

```python
import numpy as np, os, pandas as pd
print(os.path.exists('/work/notes.md'))
if os.path.exists('/work/notes.md'):
    print(open('/work/notes.md').read())
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print(list(tr.keys()))
print(tr['phase_names'])
print(OBS_FIELDS)
print('train success', tr['success'].mean(), 'target success', tg['success'].mean())
print('train return', tr['episode_return'].mean(), 'target return', tg['episode_return'].mean())
pn = list(tr['phase_names'])
for k,n in enumerate(pn):
    a = tr['phase_first_step'][:,k]; b = tg['phase_first_step'][:,k]
    print(n, 'train reached %.2f median %s'%((a>=0).mean(), np.median(a[a>=0]) if (a>=0).any() else None),
          '| target reached %.2f median %s'%((b>=0).mean(), np.median(b[b>=0]) if (b>=0).any() else None))
print(pd.read_csv('/data/rollout_labels.csv').head(25))
```