HYPOTHESIS: unknown

I have not looked at any data yet. First step is to load the training and target rollouts and compare them: success rates, returns, and how the observations and actions differ for episodes that start from the same initial state. I'll also check my notes folder in case this is a restart. If the target observations differ systematically (for example in joint velocities, joint accelerations or gripper signals), that points to the environmental change. Differences only in outcomes would point to dynamics changes instead.

```python
import numpy as np, pandas as pd, os
print(os.listdir('/work'))
if os.path.exists('/work/notes.md'): print(open('/work/notes.md').read())
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print(tr.files)
print({k: tr[k].shape for k in tr.files})
print({k: tg[k].shape for k in tg.files})
print('train succ', tr['success'].mean(), 'ret', tr['episode_return'].mean())
print('target succ', tg['success'].mean(), 'ret', tg['episode_return'].mean())
print('train first20 succ', tr['success'][:20].mean(), tr['episode_return'][:20].mean())
print(OBS_FIELDS)
print(tg['success'].astype(int), tr['success'][:20].astype(int))
```