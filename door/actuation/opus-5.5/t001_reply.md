HYPOTHESIS: unknown

Nothing has run yet. I'll start by loading the policy, the rollout labels and both rollout sets. Then I'll compare success rates and returns between the training rollouts and the 20 matched target rollouts. I'll also look at how the task-phase variables (handle_qpos, hinge_qpos, eef distance to the handle) evolve, so I can see in which phase the target episodes diverge. A clear divergence point would point toward a hypothesis. Similar trajectories with different final outcomes would point to a subtle dynamics difference.

```python
import numpy as np, pandas as pd, os, json
np.set_printoptions(precision=4, suppress=True, linewidth=180)
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print(tr.files)
print({k: tr[k].shape for k in tr.files})
print({k: tg[k].shape for k in tg.files})
lab = pd.read_csv('/data/rollout_labels.csv')
print(lab.groupby('file').label.value_counts())
print('train success', tr['success'].mean(), 'first20', tr['success'][:20].mean(), 'target success', tg['success'].mean())
print('train ret', tr['episode_return'][:20].round(1))
print('targ  ret', tg['episode_return'].round(1))
print(OBS_FIELDS)
print(NAMES, SHAPES)
print(NORM.keys() if hasattr(NORM,'keys') else NORM)
```