HYPOTHESIS: unknown

I have not looked at the data yet. I'll start by loading the training and target rollouts and checking success rates and returns. Then I'll compare matched episodes (same initial state) and look at where the policy's behaviour diverges: the phase of the task, the observations, and the action statistics. If the target success rate is much lower than training, I'll look at which observation channels or action effects differ.

```python
import numpy as np, pandas as pd, os
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print(list(tr.keys()))
print(tr['obs'].shape, tg['obs'].shape)
print('train succ', tr['success'].mean(), 'target succ', tg['success'].mean())
print('train ret', tr['episode_return'].mean(), 'target ret', tg['episode_return'].mean())
print('train first20 succ', tr['success'][:20].mean(), tr['episode_return'][:20].mean())
print(pd.read_csv('/data/rollout_labels.csv').head())
print(OBS_FIELDS)
print(os.listdir('/work'))
print(open('/work/notes.md').read() if os.path.exists('/work/notes.md') else 'no notes')
```