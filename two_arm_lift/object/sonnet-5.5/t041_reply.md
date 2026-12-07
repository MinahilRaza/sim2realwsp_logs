HYPOTHESIS: unknown — my earlier context and notes were lost, so I can't yet name the cause. The last run's metric labels ("landing", "never-descend") suggest it concerns how the pot is lifted or held after the grasp, but that is unconfirmed.

The last output compared candidate edits ("P2", "P3") using metrics whose definitions I no longer have. No edit is saved and the notes file is empty, so I can't safely build on those numbers. I'll rebuild the diagnosis cheaply and write findings to /work/notes.md right away so they survive another restart. First I'll compare target and training rollouts on matched seeds: phase first-steps, and when each target episode stops lifting or loses its grasp. If target failures reach and grasp on schedule but then lose the lift, that points to a dynamics change after grasping (load or arm tracking). If they diverge earlier, during reach or grasp, that points to an observation or kinematic change.

```python
import numpy as np, pandas as pd
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
pn = list(tg['phase_names'])
seeds_t = tg['seed']; 
idx_tr = {int(s):i for i,s in enumerate(tr['seed'])}
rows=[]
for e,s in enumerate(seeds_t):
    i = idx_tr[int(s)]
    ph_t = tg['phases'][e]; ph_r = tr['phases'][i]
    rows.append(dict(seed=int(s), succ_t=int(tg['success'][e]), succ_r=int(tr['success'][i]),
        ret_t=round(float(tg['episode_return'][e]),0), ret_r=round(float(tr['episode_return'][i]),0),
        **{f't_{p}':int(tg['phase_first_step'][e][k]) for k,p in enumerate(pn)},
        **{f'r_{p}':int(tr['phase_first_step'][i][k]) for k,p in enumerate(pn)},
        lift_frac_t=round(ph_t[:,4].mean(),2), lift_frac_r=round(ph_r[:,4].mean(),2),
        g0_t=round(ph_t[:,2].mean(),2), g1_t=round(ph_t[:,3].mean(),2),
        g0_r=round(ph_r[:,2].mean(),2), g1_r=round(ph_r[:,3].mean(),2)))
df = pd.DataFrame(rows)
pd.set_option('display.width',250); pd.set_option('display.max_columns',40)
print(df[['seed','succ_t','succ_r','ret_t','ret_r','t_reach0','r_reach0','t_reach1','r_reach1','t_grasp0','r_grasp0','t_grasp1','r_grasp1','t_lift','r_lift','t_success','r_success']].to_string())
print(df[['seed','lift_frac_t','lift_frac_r','g0_t','g0_r','g1_t','g1_r']].to_string())
# pot height and tilt over time in target vs train (pot_pos z)
pz_t = tg['obs'][:,:,2]; pz_r = tr['obs'][:,:,2]
print('pot z start target', pz_t[:,0].round(3)[:5], 'train', pz_r[:5,0].round(3))
open('/work/notes.md','w').write("# Notes (restarted at run 41; earlier context lost)\n- run41: rebuilding diagnosis: phase timing target vs train matched seeds\n")
```