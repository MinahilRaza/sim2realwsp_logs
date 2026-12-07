HYPOTHESIS: unknown

I have not looked at any data yet. First I will load the training and target rollouts, compare success rates and returns, and look at the matched episodes (same initial state) to see where the trajectories diverge: cube position, gripper position, gripper finger state and the actions the policy produces. The outcome that will guide the hypothesis is which observation channels differ between target and training in the same phase of the task (e.g. cube pose, eef position, gripper qpos), and whether the actions differ because the inputs differ or because the same actions have different effects.

```python
import numpy as np, pandas as pd, os
np.set_printoptions(precision=4, suppress=True, linewidth=150)
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print(tr.files)
print(OBS_FIELDS)
print('train success rate', tr['success'].mean(), 'target success rate', tg['success'].mean())
print('train returns', tr['episode_return'][:20].round(1))
print('target returns', tg['episode_return'].round(1))
print('target success', tg['success'])
lab = pd.read_csv('/data/rollout_labels.csv'); print(lab.head()); print(lab.groupby('file')['label'].value_counts())
# first observations matched
otr = tr['obs']; otg = tg['obs']
print('initial obs diff (ep0..4), max abs per field:')
for i in range(5):
    d = np.abs(otr[i,0]-otg[i,0])
    print(i, {k: d[v].max().round(5) for k,v in OBS_FIELDS.items() if d[v].max()>1e-6})
```