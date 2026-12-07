HYPOTHESIS: unknown (notes were lost; re-establishing the diagnosis from the data before editing).

The previous context was closed and the notebook is empty, so I must first rebuild the diagnosis: compare matched target/training episodes (same seeds) in phases, returns and low-level dynamics (joint tracking per step vs commanded 0.05·a, gripper closure, pot motion). The last run showed a surrogate kinematic model of the reach phase with a "gated" candidate edit that did not look better than the original, so I will not rely on it. I now load both datasets, print the phase table for the 20 matched seeds, and measure how joint positions respond to actions in both environments; a systematic difference (e.g. smaller joint response, slower gripper, pot not rising when grasped) would point to the environment change. I will write findings to /work/notes.md immediately.

```python
import numpy as np, pandas as pd, os, json
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
labels = pd.read_csv('/data/rollout_labels.csv')
print(labels.columns.tolist())
seeds_tg = tg['seed']; seeds_tr = tr['seed']
pn = list(tg['phase_names'])
print(pn)
rows=[]
for i,s in enumerate(seeds_tg):
    j = int(np.where(seeds_tr==s)[0][0])
    rows.append(dict(seed=s, tg_succ=bool(tg['success'][i]), tr_succ=bool(tr['success'][j]),
                     tg_ret=round(float(tg['episode_return'][i]),1), tr_ret=round(float(tr['episode_return'][j]),1),
                     **{f'tg_{p}':int(tg['phase_first_step'][i,k]) for k,p in enumerate(pn)},
                     **{f'tr_{p}':int(tr['phase_first_step'][j,k]) for k,p in enumerate(pn)}))
df = pd.DataFrame(rows)
pd.set_option('display.width',250); pd.set_option('display.max_columns',40)
print(df.to_string())
# joint response: delta q per step vs commanded 0.05*a
def resp(d):
    obs=d['obs']; act=d['actions']
    dq0 = obs[:,1:,19:26]-obs[:,:-1,19:26]; cmd0 = 0.05*act[:,:-1,0:7]
    dq1 = obs[:,1:,69:76]-obs[:,:-1,69:76]; cmd1 = 0.05*act[:,:-1,8:15]
    r0 = (dq0*cmd0).sum((0,1))/(cmd0*cmd0).sum((0,1)); r1=(dq1*cmd1).sum((0,1))/(cmd1*cmd1).sum((0,1))
    return r0, r1
print('train joint response ratio', np.round(resp(tr)[0],3), np.round(resp(tr)[1],3))
print('target joint response ratio', np.round(resp(tg)[0],3), np.round(resp(tg)[1],3))
# gripper qpos stats
for name,d in [('train',tr),('target',tg)]:
    o=d['obs']
    print(name,'grip0 qpos range', o[:,:,65:67].min((0,1)).round(4), o[:,:,65:67].max((0,1)).round(4),
          'grip1', o[:,:,115:117].min((0,1)).round(4), o[:,:,115:117].max((0,1)).round(4))
    print(name,'pot z range', o[:,:,2].min().round(3), o[:,:,2].max().round(3), 'pot z at t0', o[:,0,2].mean().round(4))
    print(name,'handle0 z t0', o[:,0,9].mean().round(4),'handle1 z t0', o[:,0,12].mean().round(4), 'eef0 z t0', o[:,0,56].mean().round(4), 'eef1 z t0', o[:,0,106].mean().round(4))
with open('/work/notes.md','w') as f:
    f.write('# Notes (restarted at run 41; earlier notes lost)\n')
```