HYPOTHESIS: unknown

Before forming any hypothesis I need to see the data: the policy's weights, the observation normalisation, and how matched training and target episodes differ (success, return, cube height, gripper behaviour). In this first run I'll load everything, print shapes and the success/return summaries for both environments, and compare the first few steps of matched episodes. That should show where the trajectories start to diverge. If they are identical at step 0 and diverge later, the change is in the dynamics, not the initial state.

```python
import numpy as np, pandas as pd, os, json
np.set_printoptions(precision=4, suppress=True, linewidth=160)
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print(list(tr.keys()))
for k in tr.keys(): print(k, tr[k].shape, tg[k].shape)
print(OBS_FIELDS)
print({k: (np.asarray(v).shape if hasattr(v,'shape') else v) for k,v in NORM.items()})
print('train success', tr['success'].mean(), 'return', tr['episode_return'].mean())
print('target success', tg['success'].mean(), 'return', tg['episode_return'].mean())
print('target success per ep', tg['success'].astype(int))
print('train success first 20', tr['success'][:20].astype(int))
print('seeds', tr['seed'][:20], tg['seed'])
# compare initial obs
d0 = np.abs(tr['obs'][:20,0]-tg['obs'][:,0]).max(axis=0)
print('max init obs diff per field', d0)
os.makedirs('/work', exist_ok=True)
print(os.listdir('/work'))
```