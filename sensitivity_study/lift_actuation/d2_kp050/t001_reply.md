HYPOTHESIS: unknown

Nothing has run yet. I'll start by checking whether earlier notes exist in /work/notes.md (in case this is a restart). Then I'll load both rollout files and compare overall statistics: success rates, returns, and per-field observation and action differences between matched training and target episodes. Whatever differs systematically between the matched episodes (for example the cube's height trajectory, finger positions, joint tracking, or action magnitudes) will point to what changed in the environment.

```python
import numpy as np, os, pandas as pd
print(open('/work/notes.md').read() if os.path.exists('/work/notes.md') else 'no notes')
print(edited())
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print({k: tr[k].shape for k in tr.files})
print({k: tg[k].shape for k in tg.files})
print(OBS_FIELDS)
print('train success', tr['success'].mean(), 'ret', tr['episode_return'].mean())
print('target success', tg['success'].mean(), 'ret', tg['episode_return'].mean())
print('train first20 success', tr['success'][:20].astype(int), tr['episode_return'][:20].round(0))
print('target success', tg['success'].astype(int), tg['episode_return'].round(0))
print(tr['seed'][:20], tg['seed'])
```