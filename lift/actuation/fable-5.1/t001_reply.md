HYPOTHESIS: unknown

I have no results yet. I will start by checking /work/notes.md for any prior findings, then load the training and target rollouts and compare matched episodes (same initial states, i = 0..19) to see where the trajectories diverge: success rates, returns, cube position, gripper position, actions over time. This should reveal what in the target environment differs (e.g. cube pose offset, dynamics change, observation shift). Confirmation would be a systematic observable difference between target and training observations or between commanded and realised motion.

```python
import os, numpy as np, pandas as pd
print(open('/work/notes.md').read() if os.path.exists('/work/notes.md') else 'no notes')
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print(list(tr.keys()))
print(tr['obs'].shape, tg['obs'].shape)
print('train success', tr['success'].mean(), 'target success', tg['success'].mean())
print('train returns (first 20)', np.round(tr['episode_return'][:20],1))
print('target returns', np.round(tg['episode_return'],1))
print('target success', tg['success'].astype(int))
print('train success first20', tr['success'][:20].astype(int))
print(OBS_FIELDS)
print(NAMES, SHAPES)
```