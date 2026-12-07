HYPOTHESIS: unknown

I have not looked at anything yet. I will first list the files and data shapes, then check notes.md in case the session was restarted. After that I will compare returns, success and basic per-phase statistics between the matched training and target episodes. The comparison should show whether the difference lies in the sensors, the actuation, the dynamics or the object. Any field that already differs at step 0 points to a sensor or initial-state change. Differences that only appear after actions point to dynamics or actuation.

```python
import os, numpy as np, pandas as pd
print(os.listdir('/data'), os.listdir('/work'))
if os.path.exists('/work/notes.md'): print(open('/work/notes.md').read())
tr = dict(np.load('/data/train_rollouts.npz', allow_pickle=True)); tg = dict(np.load('/data/target_rollouts.npz', allow_pickle=True))
for k in tr: print(k, tr[k].shape, tg[k].shape)
print(OBS_FIELDS, edited())
seeds = tg['seed']; m = np.array([int(np.where(tr['seed']==s)[0][0]) for s in seeds])
print('train success', tr['success'].mean())
for i,s in enumerate(seeds):
    print(s, 'tgt', tg['success'][i], round(float(tg['episode_return'][i]),1), '| train', tr['success'][m[i]], round(float(tr['episode_return'][m[i]]),1))
d0 = tg['obs'][:,0]-tr['obs'][m,0]
for k,sl in OBS_FIELDS.items():
    print(k, np.abs(d0[:,sl]).max(0).round(5))
print('a', np.abs(tg['actions'][:,0]-tr['actions'][m,0]).max(0))
```