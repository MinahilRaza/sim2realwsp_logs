HYPOTHESIS: unknown

I have not yet looked at the data. I will start by loading the policy weights and both rollout files, checking the success labels and returns, and comparing matched episodes (same seed, i = 0..19) between training and target to see where the trajectories diverge (door/handle positions, handle turning, hinge angle, gripper). This will tell me whether the target differs in observations (e.g. door geometry/position shift), dynamics (e.g. stiffer latch, heavier door), or something else. The outcome that would direct the hypothesis is which observation fields differ at step 0 (static environment difference) versus which diverge only over time (dynamics difference).

```python
import numpy as np, pandas as pd, os
np.set_printoptions(precision=4, suppress=True, linewidth=160)
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print(tr.files)
print(tr['obs'].shape, tg['obs'].shape)
print("train success:", tr['success'].mean(), "target success:", tg['success'].mean())
print("train returns:", tr['episode_return'][:20].round(1))
print("target returns:", tg['episode_return'].round(1))
print(OBS_FIELDS)
print(NORM.keys() if hasattr(NORM,'keys') else type(NORM))
labels = pd.read_csv('/data/rollout_labels.csv'); print(labels.head()); print(labels.groupby('file').label.value_counts())
```