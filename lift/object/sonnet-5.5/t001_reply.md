HYPOTHESIS: unknown

I haven't looked at the data yet. First I'll read `/work/notes.md` in case a previous session left notes, then compare the target and training rollouts on matched episodes: success rates, returns, and how the observations and actions differ by phase. Differences in dynamics-related observations (joint velocity, acceleration, gripper qpos or qvel) or in how actions turn into motion would point to the cause. I'll refine the hypothesis from that comparison.

```python
import os, numpy as np, pandas as pd
print(os.path.exists('/work/notes.md'))
if os.path.exists('/work/notes.md'):
    print(open('/work/notes.md').read())
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print({k: tr[k].shape for k in tr.files})
print({k: tg[k].shape for k in tg.files})
print('train success', tr['success'].mean(), 'target success', tg['success'].mean())
print('train ret', tr['episode_return'].mean(), 'target ret', tg['episode_return'].mean())
print('matched train success (0-19)', tr['success'][:20].mean(), tr['episode_return'][:20].mean())
print(OBS_FIELDS)
print(edited())
```