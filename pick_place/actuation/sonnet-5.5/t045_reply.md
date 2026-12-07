HYPOTHESIS: The target environment has a 2-step action delay (arm and gripper) and a softer arm controller (kp about 19-20 instead of 50), which make the arm slower and the policy's velocity-based gripper gate too weak, so it closes early; the delayed loop also drives a slow limit cycle.

Run 41 failed with a syntax error. A stray `</parameter>` tag had ended up inside my code block, so nothing was computed. I'm resending the same check without it. It tests whether a7 still closes in the 10 steps before grasp onset, stays closed during lift and carry, and opens after placing. It also gives the first sustained close (3 consecutive a7>0 steps) with its distance, per target episode and in training. The edit is supported if a7 stays positive while the carton is held, opens after placing, and the sustained first close happens at a smaller carton distance in the target data than under the original policy.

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
    grasp = ph[..., 1]; lift = ph[..., 2]; carry = ph[..., 3]; place = ph[..., 4]
    print(f"== {nm}")
    for lab_, m in [('grasp', grasp), ('lift', lift), ('carry', carry), ('placed', place)]:
        print(f"   {lab_:6s} n={m.sum():6d} frac a7>0: orig {(ao[..., 7][m] > 0).mean():.3f} edit {(ae[..., 7][m] > 0).mean():.3f}   mean a7 orig {ao[..., 7][m].mean():+.2f} edit {ae[..., 7][m].mean():+.2f}")
    wins_o, wins_e, dists = [], [], []
    for e in range(obs.shape[0]):
        g = np.where(grasp[e])[0]
        if len(g) and g[0] >= 10:
            s = g[0]
            wins_o.append(ao[e, s-10:s, 7]); wins_e.append(ae[e, s-10:s, 7])
            dists.append(np.linalg.norm(obs[e, s-10:s, 0:3], axis=-1))
    wins_o = np.array(wins_o); wins_e = np.array(wins_e); dists = np.array(dists)
    print(f"   10 steps before grasp onset (n={len(wins_o)}): frac a7>0 orig {(wins_o > 0).mean():.3f} edit {(wins_e > 0).mean():.3f}; mean |m2e| {dists.mean():.3f}")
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
        print(df[['sus_orig', 'd_orig', 'sus_edit', 'd_edit', 'grasp_onset']].describe().loc[['mean', '25%', '50%', '75%']].round(3).to_string())
        print("   corr(sus_orig, grasp_onset)", np.corrcoef(df.sus_orig, df.grasp_onset)[0, 1].round(3))
```