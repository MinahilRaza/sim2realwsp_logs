HYPOTHESIS: unknown

I have not yet looked at the data, so I have no explanation yet. First I will load the training and target rollouts, check success rates and returns, and compare matched episodes (same initial state) step by step to see where the trajectories diverge: cube position, gripper-to-cube distance, eef position, joint positions, gripper state, and the actions taken. The first divergence between a matched pair of episodes will indicate what the target environment changes (e.g. different dynamics, different observation offset, different cube/table geometry). Confirmation would be a consistent, systematic difference in some observation or in the action-to-outcome mapping across all 20 target episodes.

```python
import numpy as np, pandas as pd, os
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print(tr.files)
print('train success', tr['success'].mean(), 'target success', tg['success'].mean())
print('train returns', tr['episode_return'][:20].round(1))
print('target returns', tg['episode_return'].round(1))
print(OBS_FIELDS)
print(NORM.keys() if hasattr(NORM,'keys') else NORM)
otr, otg = tr['obs'], tg['obs']
atr, atg = tr['actions'], tg['actions']
# initial obs comparison for matched episodes
d0 = otr[:20,0,:] - otg[:20,0,:]
print('max abs diff of initial obs per field:')
for k,v in OBS_FIELDS.items():
    print(k, np.abs(d0[:,v]).max().round(5))
```