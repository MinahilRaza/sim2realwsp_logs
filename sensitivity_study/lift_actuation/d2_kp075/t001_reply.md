HYPOTHESIS: unknown

No results yet. I start by loading the data and weights, reading any notes left in /work, and comparing matched target and training episodes: returns, success, first-step observations, and when trajectories diverge. The first-step observations show whether the initial state or the observations themselves differ. The early transitions show whether the action-to-motion dynamics differ. If early transitions with the same observation and action give different next states, the change is in actuation or dynamics. If they match until contact, it is in the grasp, object or friction.

```python
import os, numpy as np, pandas as pd
print(os.listdir('/work'), os.listdir('/data'))
if os.path.exists('/work/notes.md'): print(open('/work/notes.md').read())
tr=dict(np.load('/data/train_rollouts.npz',allow_pickle=True)); ta=dict(np.load('/data/target_rollouts.npz',allow_pickle=True))
for k,v in tr.items(): print(k,v.shape,ta[k].shape)
print(OBS_FIELDS); print(SHAPES); print({k:(np.shape(v)) for k,v in NORM.items()}, NORM.get('epsilon'),NORM.get('clip_obs'))
print('train success',tr['success'].mean(),'fails',np.where(~tr['success'].astype(bool))[0])
rows=[]
for i,s in enumerate(ta['seed']):
    j=list(tr['seed']).index(s)
    rows.append((i,s,bool(ta['success'][i]),ta['episode_return'][i],bool(tr['success'][j]),tr['episode_return'][j],
      np.abs(ta['obs'][i,0]-tr['obs'][j,0]).max(), int(ta['is_success'][i].argmax()) if ta['is_success'][i].any() else -1, ta['is_success'][i].sum(), int(tr['is_success'][j].argmax()), tr['is_success'][j].sum()))
print(pd.DataFrame(rows,columns='i seed tgt ret trs trret d0 tfirst tnsucc trfirst trnsucc'.split()).to_string())
```