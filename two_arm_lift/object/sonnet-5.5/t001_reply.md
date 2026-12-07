HYPOTHESIS: unknown. I haven't looked at the data yet.

First I'll load the training and target rollouts and compare the matched episodes (same seed means same initial state). I'll look at success, return and first-phase steps per seed to see where the target episodes diverge: reach, grasp, lift or hold. If the failures cluster at one phase, for example grasps that form but lifts that don't reach 10 cm, that will point to a physical difference like pot mass or friction. If failures happen before contact, it points to a kinematic or observation difference. I'll also start /work/notes.md.

```python
import numpy as np, pandas as pd, os, json
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print(tr.files)
print({k: tr[k].shape for k in tr.files})
print({k: tg[k].shape for k in tg.files})
pn = list(tg['phase_names']); print(pn)
lab = pd.read_csv('/data/rollout_labels.csv')
print(lab.head(3))
seeds_tg = tg['seed']
rows=[]
for e,s in enumerate(seeds_tg):
    i = int(np.where(tr['seed']==s)[0][0])
    rows.append(dict(seed=int(s), tg_succ=bool(tg['success'][e]), tr_succ=bool(tr['success'][i]),
                     tg_ret=round(float(tg['episode_return'][e]),1), tr_ret=round(float(tr['episode_return'][i]),1),
                     tg_first=list(tg['phase_first_step'][e]), tr_first=list(tr['phase_first_step'][i])))
df = pd.DataFrame(rows); pd.set_option('display.width',250)
print(df.to_string())
print('train success', tr['success'].mean(), 'mean return', tr['episode_return'].mean())
os.makedirs('/work', exist_ok=True)
```