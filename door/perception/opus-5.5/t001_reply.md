HYPOTHESIS: unknown

Nothing has been run yet. First I'll load the policy and both rollout sets and compare matched episodes. I'll look at success rates, returns, and how hinge_qpos, handle_qpos and handle distance evolve over time in training versus target. I'll also check whether any observation that should be fixed at the start of an episode (door pose, handle pose, joint positions) differs between matched episodes. Such a difference would point to a change in geometry or the observation, rather than in dynamics. Each finding will then decide which hypothesis about the environment change I test next.

```python
import numpy as np, pandas as pd, os, json
np.set_printoptions(precision=4, suppress=True, linewidth=160)
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print(tr.files)
print({k: tr[k].shape for k in tr.files})
print({k: tg[k].shape for k in tg.files})
print(OBS_FIELDS)
print(NAMES, SHAPES)
print('train success', tr['success'].mean(), 'target success', tg['success'].mean())
print('train returns first20', tr['episode_return'][:20].round(1))
print('target returns', tg['episode_return'].round(1))
print('seeds tr', tr['seed'][:20], 'tg', tg['seed'])
labels = pd.read_csv('/data/rollout_labels.csv'); print(labels.head()); print(labels.groupby('file').label.value_counts())
```