HYPOTHESIS: unknown

I have not looked at any data yet. First I will load the training and target rollouts, compare success rates and returns, and look at how the key observed quantities (hinge_qpos, handle_qpos, handle-to-eef distance, gripper state) evolve in matched episodes (same initial state, i = 0..19) between training and target. The difference in trajectories should reveal what is different in the target environment (e.g. a changed door position/geometry, a stiffer handle or hinge, a mirrored handle direction, a sensor offset). Confirmation would be a clear systematic divergence in some observation channel at the moment the policy's behaviour diverges.

```python
import numpy as np, pandas as pd, os
np.set_printoptions(precision=4, suppress=True, linewidth=160)
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print(tr.files)
print({k: tr[k].shape for k in tr.files if hasattr(tr[k],'shape')})
print({k: tg[k].shape for k in tg.files if hasattr(tg[k],'shape')})
print("train success rate", tr['success'].mean(), "target success rate", tg['success'].mean())
print("train returns", tr['episode_return'][:20])
print("target returns", tg['episode_return'])
print("target success", tg['success'].astype(int))
print("train success first 20", tr['success'][:20].astype(int))
print(OBS_FIELDS)
print(NORM.keys() if hasattr(NORM,'keys') else NORM)
lab = pd.read_csv('/data/rollout_labels.csv'); print(lab.head()); print(lab.groupby('file')['label'].value_counts())
```