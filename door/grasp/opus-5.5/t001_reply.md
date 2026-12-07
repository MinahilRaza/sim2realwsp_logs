HYPOTHESIS: unknown

Nothing has been run yet, so I have no evidence about the target environment. First I'll load the policy, the rollouts and the labels. I'll compare success rates and returns between the training rollouts and the target rollouts, and check whether any notes from an earlier session exist in /work. Then I'll compare matched episodes 0..19, where the initial states are the same, to find the first point where observations or behaviour diverge. Two things would point to the cause: a systematic offset in some observation channel at step 0, or a difference in how the joints respond to the same actions.

```python
import numpy as np, os, pandas as pd
print(os.listdir('/data'), os.listdir('/work') if os.path.exists('/work') else None)
if os.path.exists('/work/notes.md'): print(open('/work/notes.md').read())
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print(tr.files)
for k in tr.files: print(k, tr[k].shape, tg[k].shape)
print('train success', tr['success'].mean(), 'target success', tg['success'].mean())
print('train ret', tr['episode_return'][:20].round(1))
print('targ ret', tg['episode_return'].round(1))
print('train succ first20', tr['success'][:20].astype(int))
print('targ succ', tg['success'].astype(int))
print(OBS_FIELDS)
print(NORM.keys() if hasattr(NORM,'keys') else NORM)
```