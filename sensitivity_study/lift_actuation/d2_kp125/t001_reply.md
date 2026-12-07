HYPOTHESIS: unknown

No data has been examined yet. I will start by loading the notes (in case this is a restart), the weights and both rollout files. I will print shapes, labels, success rates and basic per-field differences between target episodes and their matched training episodes. A difference at step 0 would point to a sensor or kinematic change, while a difference that grows over time would point to a dynamics change such as joint tracking, gripper, friction, mass or delay.

```python
import os, numpy as np, pandas as pd
if os.path.exists('/work/notes.md'): print(open('/work/notes.md').read())
print(os.listdir('/data'), os.listdir('/work'), edited())
tr=np.load('/data/train_rollouts.npz',allow_pickle=True); ta=np.load('/data/target_rollouts.npz',allow_pickle=True)
for k in tr.files: print(k,tr[k].shape, ta[k].shape)
print(OBS_FIELDS)
print('train succ',tr['success'].mean(),'ret',tr['episode_return'].mean())
print('target seeds',ta['seed'],'succ',ta['success'].astype(int),'ret',np.round(ta['episode_return'],0))
sd=ta['seed']; idx=[int(np.where(tr['seed']==s)[0][0]) for s in sd]
print('train matched succ',tr['success'][idx].astype(int),'ret',np.round(tr['episode_return'][idx],0))
for f,sl in OBS_FIELDS.items():
    d0=ta['obs'][:,0,sl]-tr['obs'][idx][:,0,sl]
    d=ta['obs'][:,:,sl]-tr['obs'][idx][:,:,sl]
    print(f, 'step0 mean',np.round(d0.mean(0),4),'absmax',np.round(np.abs(d0).max(0),4))
```