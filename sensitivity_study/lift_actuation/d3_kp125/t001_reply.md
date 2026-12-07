HYPOTHESIS: unknown

No results yet. I will first load the data and compare per-episode statistics between training and target rollouts: success, returns, and matched seeds. I also want to know which phases of the task differ (reach, grasp, lift, hold). I will check that the recorded actions equal the policy's output on the recorded observations, because a mismatch would point to an action-side or observation-side difference. This first look does not test a specific hypothesis. Differences in the initial observation, tracking gain or grasp geometry would each point to a different cause.

```python
import numpy as np, pandas as pd, os
print(os.listdir('/data'), os.listdir('/work'))
if os.path.exists('/work/notes.md'): print(open('/work/notes.md').read())
tr=dict(np.load('/data/train_rollouts.npz',allow_pickle=True)); tg=dict(np.load('/data/target_rollouts.npz',allow_pickle=True))
for k,v in tr.items(): print(k,v.shape,tg[k].shape)
print(OBS_FIELDS, NORM.keys() if hasattr(NORM,'keys') else NORM)
W=load_original
P={k:load_original(k) for k in NAMES}
print({k:v.shape for k,v in P.items()})
print('train succ',tr['success'].mean(), 'fails', np.where(~tr['success'].astype(bool))[0])
idx=[int(s) for s in tg['seed']]
df=pd.DataFrame(dict(seed=idx,tr_s=tr['success'][idx],tg_s=tg['success'],tr_ret=tr['episode_return'][idx],tg_ret=tg['episode_return']))
print(df)
# action consistency
for nm,d in (('tr',tr),('tg',tg)):
    o=d['obs'].reshape(-1,60); a=d['actions'].reshape(-1,8)
    pa=np.array(policy_act(P,o))
    print(nm,'max action diff',np.abs(pa-a).max(), np.abs(pa-a).mean(0))
# initial obs diff
d0=tg['obs'][:,0]-tr['obs'][idx,0]
print('init obs abs diff mean'); print(np.round(np.abs(d0).mean(0),4))
```