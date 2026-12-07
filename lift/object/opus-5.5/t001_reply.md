HYPOTHESIS: unknown

Nothing has run yet, so I have no evidence about how the target environment differs. First I will load both rollout files and the labels and compare summary statistics: success rates, returns, and how matched episodes (same seed and initial state) diverge over time. I will look at cube height, gripper-to-cube distance, gripper finger positions, and the gripper command in both environments. A clear divergence in one phase (reach, grasp, or lift) would point to the cause. I will also check whether a notes file from an earlier session exists.

```python
import numpy as np, pandas as pd, os
np.set_printoptions(precision=4, suppress=True, linewidth=160)
print(open('/work/notes.md').read() if os.path.exists('/work/notes.md') else 'no notes')
tr = dict(np.load('/data/train_rollouts.npz', allow_pickle=True))
tg = dict(np.load('/data/target_rollouts.npz', allow_pickle=True))
for k,v in tr.items(): print(k, v.shape, v.dtype)
print(OBS_FIELDS)
lab = pd.read_csv('/data/rollout_labels.csv'); print(lab.groupby('file').label.value_counts())
print('train succ', tr['success'].mean(), 'ret', tr['episode_return'].mean())
print('target succ', tg['success'].mean(), 'ret', tg['episode_return'].mean())
print('target per-ep succ', tg['success'].astype(int), '\ntrain first20', tr['success'][:20].astype(int))
print('target ret', tg['episode_return'].round(1)); print('train ret 20', tr['episode_return'][:20].round(1))
print(tr['seed'][:20], tg['seed'])
```