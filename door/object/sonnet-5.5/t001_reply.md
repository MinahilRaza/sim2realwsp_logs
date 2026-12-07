HYPOTHESIS: unknown

I have not looked at the data yet. I'll begin by loading the files, listing the labels, and comparing target and training rollouts on matched episodes. That gives success rates, returns, and which observation fields or action statistics differ most between the two environments. If the target returns are much lower, the next step is to find the phase where the failures start (reaching, turning the handle, or pulling).

```python
import numpy as np, pandas as pd, os
print(os.listdir('/data'), os.listdir('/work'))
lab = pd.read_csv('/data/rollout_labels.csv')
print(lab.groupby(['file','label']).size())
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print({k: tr[k].shape for k in tr.files})
print(OBS_FIELDS)
print("train succ", tr['success'].mean(), "ret", tr['episode_return'].mean())
print("target succ", tg['success'].mean(), "ret", tg['episode_return'].mean())
print(tg['episode_return'])
print(tr['episode_return'][:20])
print(NORM.keys() if hasattr(NORM,'keys') else NORM)
```