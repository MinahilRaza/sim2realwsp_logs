HYPOTHESIS: unknown. My notes are empty after the restart, so I need to rebuild the diagnosis from the data before I edit anything.

The last run showed that the finger gap when contact starts in the target episodes (0.042–0.052 m) is inside the training range (0.031–0.063 m). So carton width or gripper opening at contact is probably not the difference. I will reload both datasets and compare each target episode with its matched training episode (same seed) on four things: when each phase first occurs, joint tracking (how much the joints move per unit of action), gripper behaviour and carton motion. Any physical change, such as controller gain, carton mass or friction, should show up as a systematic difference in these. I will also start /work/notes.md so findings survive another restart.

```python
import numpy as np, pandas as pd, os
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
lab = pd.read_csv('/data/rollout_labels.csv')
print(lab.columns.tolist())
seeds_tg = tg['seed']; print('target seeds', seeds_tg, 'succ', tg['success'].astype(int))
pn = list(tg['phase_names'])
print(pn)
for i,s in enumerate(seeds_tg):
    j = int(np.where(tr['seed']==s)[0][0])
    print(f"seed {s:2d} TG succ {int(tg['success'][i])} ret {tg['episode_return'][i]:6.1f} first {tg['phase_first_step'][i]} | TR succ {int(tr['success'][j])} ret {tr['episode_return'][j]:6.1f} first {tr['phase_first_step'][j]}")
# joint tracking: dq per step vs 0.05*a
def track(d):
    q = d['obs'][:,:,14:21]; a = d['actions'][:,:,:7]
    dq = q[:,1:]-q[:,:-1]; tgt = 0.05*np.clip(a[:,:-1],-1,1)
    num = (dq*tgt).sum((0,1)); den = (tgt*tgt).sum((0,1))
    return num/den
print('tracking gain train', np.round(track(tr),3))
print('tracking gain target', np.round(track(tg),3))
# gripper qpos stats
for nm,d in [('train',tr),('target',tg)]:
    g = d['obs'][:,:,60:62]; a7 = d['actions'][:,:,7]
    print(nm,'gripper qpos when a7>0.5 mean', np.round(g[a7>0.5].mean(0),4), 'when a7<-0.5', np.round(g[a7<-0.5].mean(0),4))
    mz = d['obs'][:,:,9]; print(nm,'milk z start mean', mz[:,0].mean().round(4))
```