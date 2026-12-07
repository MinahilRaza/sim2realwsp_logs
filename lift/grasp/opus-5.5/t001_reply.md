HYPOTHESIS: unknown

Nothing has been run yet. I first need to know how the target rollouts differ from the matched training rollouts. I will load both datasets and compare success rates, returns and reward profiles. I will also check where the cube and gripper end up: did the policy reach the cube, did it grasp, did it lift? I will also start /work/notes.md. A clear phase where target episodes diverge from their matched training episodes (for example reaching, grasping or lifting) would point to the kind of environment change.

```python
import numpy as np, pandas as pd, os
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print(tr.files)
print({k: tr[k].shape for k in tr.files})
print({k: tg[k].shape for k in tg.files})
print(OBS_FIELDS)
print('train success', tr['success'].mean(), 'target success', tg['success'].mean())
print('train return', tr['episode_return'].mean(), 'target return', tg['episode_return'].mean())
print('train seeds[:20]', tr['seed'][:20]); print('target seeds', tg['seed'])
labels = pd.read_csv('/data/rollout_labels.csv'); print(labels.head()); 
for i in range(20):
    print(i, 'train', tr['success'][i], round(tr['episode_return'][i],1), 'target', tg['success'][i], round(tg['episode_return'][i],1))
```