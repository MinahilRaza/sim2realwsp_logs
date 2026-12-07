HYPOTHESIS: unknown

I have not yet looked at the data. I will start by loading the training and target rollouts, checking success rates and returns, and comparing the matched episodes (same initial state) to see where the trajectories diverge: door/handle positions, hinge and handle angles, joint positions, and actions. If the target environment differs in an observable way (e.g. door placement, handle geometry, latch stiffness, joint dynamics), the first steps of matched episodes should already show it in the observations or in the response of the state to the same actions.

```python
import numpy as np, pandas as pd, os
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print(list(tr.keys()))
print(tr['obs'].shape, tg['obs'].shape)
print('train success', tr['success'].mean(), 'target success', tg['success'].mean())
print('train returns', np.round(tr['episode_return'][:20],1))
print('target returns', np.round(tg['episode_return'],1))
print(tg['success'].astype(int))
print(OBS_FIELDS)
# compare first observation of matched episodes
d0 = tg['obs'][:,0,:] - tr['obs'][:20,0,:]
print('max abs diff first obs per field:')
for k,s in OBS_FIELDS.items():
    print(k, np.round(np.abs(d0[:,s]).max(),5))
```