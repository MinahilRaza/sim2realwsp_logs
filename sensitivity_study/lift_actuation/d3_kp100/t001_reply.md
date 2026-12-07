HYPOTHESIS: unknown

I have no results yet. I will first load the data and check the shapes, labels and returns. Then I will compare training and target rollouts with matched seeds at the first step: initial observations, first actions, and the first joint response. If the initial observations differ, that points to a sensor or geometry shift. If they match but the response to the same action differs, that points to a dynamics or actuation shift.

```python
import numpy as np, pandas as pd, os
np.set_printoptions(precision=4, suppress=True, linewidth=180)
if os.path.exists('/work/notes.md'): print(open('/work/notes.md').read())
print(edited())
lab=pd.read_csv('/data/rollout_labels.csv'); print(lab.groupby(['file','label']).episode_return.describe())
T=dict(np.load('/data/train_rollouts.npz',allow_pickle=True)); G=dict(np.load('/data/target_rollouts.npz',allow_pickle=True))
for k in T: print(k,T[k].shape,G[k].shape)
print(OBS_FIELDS); print(SHAPES)
sg=G['seed']; print(sg, G['success'].astype(int)); 
oT=T['obs'][sg]; oG=G['obs']; aT=T['actions'][sg]; aG=G['actions']
print('train success of matched', T['success'][sg].astype(int), 'all', T['success'].mean())
print('return tgt',G['episode_return'].round(0)); print('return trn',T['episode_return'][sg].round(0))
for k,s in OBS_FIELDS.items():
    d=np.abs(oG[:,0,s]-oT[:,0,s]); print(k,'t0 maxdiff',d.max(0), ' t1 maxdiff',np.abs(oG[:,1,s]-oT[:,1,s]).max(0))
print('a0 diff',np.abs(aG[:,0]-aT[:,0]).max())
W=load_original('W0'); print(NORM if not isinstance(NORM,dict) else {k:(v if np.ndim(v)==0 else np.asarray(v).round(4)) for k,v in NORM.items()})
```