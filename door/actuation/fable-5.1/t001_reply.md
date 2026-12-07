HYPOTHESIS: unknown

I have not yet looked at any data, so I have no explanation yet. My first step is to load the training and target rollouts, compare success rates and returns, and then compare matched episodes (same initial state) step by step to find where and how the target rollouts diverge from the training rollouts (e.g., in observations like door_pos/handle_pos, hinge_qpos, handle_qpos, or joint tracking). This will tell me what the environment difference is (e.g., door placement shift, handle direction, friction/impedance). I will also check the notes file in case this is a restarted session.

```python
import numpy as np, os, pandas as pd
print(open('/work/notes.md').read() if os.path.exists('/work/notes.md') else 'no notes')
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print(tr.files)
print(tr['obs'].shape, tg['obs'].shape)
print('train success', tr['success'].mean(), 'target success', tg['success'].mean())
print('train returns', np.round(tr['episode_return'][:20],1))
print('target returns', np.round(tg['episode_return'],1))
print('train succ first20', tr['success'][:20].astype(int))
print('target succ', tg['success'].astype(int))
print(OBS_FIELDS)
print(NORM.keys() if hasattr(NORM,'keys') else NORM)
```