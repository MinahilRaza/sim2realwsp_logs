HYPOTHESIS: unknown

No results yet. I'll start by checking the notes file in case this is a restart, then load both data sets and compare the headline numbers: success, returns, and per-episode summaries for matched seeds. I also want to confirm that `policy_act` reproduces the recorded actions in both environments. If it does, the policy input and output are recorded faithfully and the difference is in the dynamics or the sensors rather than in logging. If it does not, then observation or action corruption is a candidate.

```python
import os, numpy as np, pandas as pd
print(os.listdir('/work'), os.listdir('/data'))
if os.path.exists('/work/notes.md'): print(open('/work/notes.md').read())
print(edited())
tr = dict(np.load('/data/train_rollouts.npz', allow_pickle=True))
tg = dict(np.load('/data/target_rollouts.npz', allow_pickle=True))
for k,v in tr.items(): print(k, v.shape, v.dtype, tg[k].shape)
print(OBS_FIELDS); print(SHAPES)
W = {n: load_original(n) for n in NAMES}
for d,n in ((tr,'train'),(tg,'target')):
    a = np.array(policy_act(W, d['obs'].reshape(-1,60))).reshape(d['actions'].shape)
    print(n, 'max|policy-act|', np.abs(a-d['actions']).max(), 'success', d['success'].mean(), 'return', d['episode_return'].mean())
print('train seeds', tr['seed'][:10])
rows=[]
for e in range(20):
    s=int(tg['seed'][e]); i=int(np.where(tr['seed']==s)[0][0])
    o=tg['obs'][e]; ot=tr['obs'][i]
    F=OBS_FIELDS
    rows.append(dict(seed=s, tg_succ=bool(tg['success'][e]), tr_succ=bool(tr['success'][i]), tg_ret=round(float(tg['episode_return'][e]),1), tr_ret=round(float(tr['episode_return'][i]),1),
        z0=round(float(o[0,2]),4), zmax=round(float(o[:,2].max()),3), zend=round(float(o[-1,2]),3), tr_zend=round(float(ot[-1,2]),3), init_obs_diff=round(float(np.abs(o[0]-ot[0]).max()),5), dmin=round(float(np.linalg.norm(o[:,F['gripper_to_cube_pos']],axis=1).min()),4)))
pd.set_option('display.width',200); print(pd.DataFrame(rows).to_string())
```