HYPOTHESIS: The target environment has a 2-step action delay (arm and gripper) and a softer arm controller (kp about 19-20 instead of 50), which make the arm slower and the policy's velocity-based gripper gate too weak, so it closes early; the delayed loop also drives a slow limit cycle.

The "first a7>0" metric is dominated by a one-step spike at the start of the episode (step 4-6), so it is misleading. Under the edit the first positive a7 moves from step 4 to 30 in the target data and from 6 to 60 in training, with a median distance of 0.085 m in training. The more useful numbers are that a7 flips are rare while the carton is held (2.3%), and that arm |a| drops about 20%, as intended. Training pre-grasp a7 changes more (8.7% flips), so I need to check the direction of the changes. The checks are: a7 in the 10 steps before grasp onset (it must still close), during lift and carry (it must stay closed), and after placing (it must open). I'll also compute the first sustained close (3 consecutive steps of a7>0) with its distance, per target episode and next to the original outcome.

```python
import numpy as np, pandas as pd
lab = pd.read_csv('/data/rollout_labels.csv')
print(lab.groupby(lab['file'])['label'].value_counts().to_string())

def sustained_first(a7, k=3, start=3):
    pos = a7 > 0
    for t in range(start, len(a7) - k):
        if pos[t:t+k].all():
            return t
    return -1

for nm, D in [('target', tg), ('train', tr)]:
    obs = D['obs']; ph = D['phases']; ao, ae = res[nm]
    names = ['reach','grasp','lift','carry','place','back_off']
    grasp = ph[..., 1]; lift = ph[..., 2]; carry = ph[..., 3]; place = ph[..., 4]
    print(f"== {nm}")
    for lab_, m in [('grasp', grasp), ('lift', lift), ('carry', carry), ('placed', place)]:
        print(f"   {lab_:6s} n={m.sum():6d} frac a7>0: orig {(ao[...,7][m]>0).mean():.3f} edit {(ae[...,7][m]>0).mean():.3f}   mean a7 orig {ao[...,7][m].mean():+.2f} edit {ae[...,7][m].mean():+.2f}")
    # 10 steps before first grasp onset
    wins_o, wins_e, dists = [], [], []
    for e in range(obs.shape[0]):
        g = np.where(grasp[e])[0]
        if len(g) and g[0] >= 10:
            s = g[0]
            wins_o.append(ao[e, s-10:s, 7]); wins_e.append(ae[e, s-10:s, 7])
            dists.append(np.linalg.norm(obs[e, s-10:s, 0:3], axis=-1))
    wins_o = np.array(wins_o); wins_e = np.array(wins_e); dists = np.array(dists)
    print(f"   10 steps before grasp onset (n={len(wins_o)}): frac a7>0 orig {(wins_o>0).mean():.3f} edit {(wins_e>0).mean():.3f}; mean |m2e| {dists.mean():.3f}")
    # sustained first close
    rows = []
    for e in range(obs.shape[0]):
        so = sustained_first(ao[e, :, 7]); se = sustained_first(ae[e, :, 7])
        dO = np.linalg.norm(obs[e, so, 0:3]) if so >= 0 else np.nan
        dE = np.linalg.norm(obs[e, se, 0:3]) if se >= 0 else np.nan
        g = np.where(grasp[e])[0]
        rows.append((e, so, dO, se, dE, g[0] if len(g) else -1, int(D['success'][e])))
    df = pd.DataFrame(rows, columns=['ep', 'sus_orig', 'd_orig', 'sus_edit', 'd_edit', 'grasp_onset', 'success'])
    if nm == 'target':
        print(df.round(3).to_string(index=False))
    else:
        print(df[['sus_orig','d_orig','sus_edit','d_edit','grasp_onset']].describe().loc[['mean','25%','50%','75%']].round(3).to_string())
        print("   corr(sus_orig, grasp_onset)", np.corrcoef(df.sus_orig, df.grasp_onset)[0,1].round(3))
</parameter>
</invoke>
```