HYPOTHESIS: The target environment makes the arm about 0.71x as fast (the joint controller behaves like the training one slowed in time by 0.71) and delays every action by two control steps; the policy's decisions depend on the joint speed it reads, so the slower arm produces premature gripper closing and sustained finger oscillation during the approach (and probably distorted arm commands elsewhere), which knocks the carton over or gives a bad grasp in most failed episodes.

The scan gives no support for anticipating the fast signals from a single observation: none of the settings (velocity plus a multiple of acceleration, shrunk acceleration or finger velocity, advanced finger opening) changes the mismatch to the two-steps-later reference by more than about 0.02, and the gripper sign agreement stays at 0.81-0.82 in the approach. The autocorrelations explain why: in the target recordings the acceleration two steps later is unrelated to the current one (-0.18 to 0.0) and the finger velocity only weakly (0.35), so there is nothing to extrapolate; the dead time cannot be compensated by a first-layer predictor for this policy. That leaves the speed reading as the supported edit, and I want to know how far its benefit extends beyond the gripper. I will repeat the matched-state comparison for the lift and carry: for target states with the carton held after the lift, find the training state of the same episode with the nearest joint configuration and compare the arm commands of training, the unchanged network on the target state, and the edited network on the target state, overall and for episode 13 (the carry that drifted to x = 0.20). If the edit moves the arm commands toward the training ones during the carry, it also addresses the path distortion.

```python
pairs_c = []
for e in range(20):
    lt = tr['phase_first_step'][e, 2]; lg = tg['phase_first_step'][e, 2]
    if lt < 0 or lg < 0: continue
    gt_idx = np.nonzero(tr['phases'][e, :, 1] & (np.arange(500) >= lt))[0]      # train: grasped after lift
    gg_idx = np.nonzero(tg['phases'][e, :, 1] & (np.arange(500) >= lg))[0]
    if len(gt_idx) < 5 or len(gg_idx) < 5: continue
    qtr = obs_tr[e, gt_idx][:, JP]
    for t in gg_idx:
        dd = np.linalg.norm(qtr - obs_tg[e, t, JP], axis=1); k = int(np.argmin(dd))
        if dd[k] < 0.06: pairs_c.append((e, t, gt_idx[k], dd[k]))
pairs_c = np.array(pairs_c)
Ec = pairs_c[:, 0].astype(int); Tgc = pairs_c[:, 1].astype(int); Trc = pairs_c[:, 2].astype(int)
print('matched lift/carry pairs:', len(pairs_c), ' episodes:', np.unique(Ec), ' median joint distance', np.round(np.median(pairs_c[:, 3]), 3))
Oc_tg = obs_tg[Ec, Tgc]; Oc_tr = obs_tr[Ec, Trc]
r_tr = policy_forward(W, Oc_tr)[5]; r_tg = policy_forward(W, Oc_tg)[5]; r_x = policy_forward(WX, Oc_tg)[5]
print('normalised joint velocity difference target - train on pairs (mean):', np.round((normalize(Oc_tg) - normalize(Oc_tr))[:, JV].mean(0), 2),
      ' after /0.71:', np.round((normalize(Xread(Oc_tg)) - normalize(Oc_tr))[:, JV].mean(0), 2))
def summ(name, o, mask=None):
    m = np.ones(len(o), bool) if mask is None else mask
    d = np.abs(o[m] - r_tr[m]); dc = np.abs(np.clip(o[m], -1, 1) - np.clip(r_tr[m], -1, 1))
    print(f'  {name:22s} pre-clip |diff to train| arm {d[:, :7].mean():.3f} per joint {np.round(d[:, :7].mean(0), 2)} gripper {d[:, 7].mean():.3f} | clipped arm {dc[:, :7].mean():.3f} per joint {np.round(dc[:, :7].mean(0), 2)}')
summ('target unchanged', r_tg); summ('target edited (X)', r_x)
m13 = Ec == 13
if m13.any():
    print('episode 13 only (n=%d):' % m13.sum()); summ('target unchanged', r_tg, m13); summ('target edited (X)', r_x, m13)
    print('   ep13 median clipped arm action  train:', np.round(np.median(np.clip(r_tr[m13], -1, 1), 0)[:7], 2))
    print('   ep13 median clipped arm action target:', np.round(np.median(np.clip(r_tg[m13], -1, 1), 0)[:7], 2))
    print('   ep13 median clipped arm action edited:', np.round(np.median(np.clip(r_x[m13], -1, 1), 0)[:7], 2))
# same analysis for approach pairs (505 pairs from before), arm pre-clip
ra_tr = out_tr; ra_tg = out_tg; ra_x = policy_forward(WX, O_tg)[5]
print('approach pairs: pre-clip arm |diff to train| unchanged', np.round(np.abs(ra_tg - ra_tr)[:, :7].mean(), 3), ' edited', np.round(np.abs(ra_x - ra_tr)[:, :7].mean(), 3),
      '| per joint unchanged', np.round(np.abs(ra_tg - ra_tr)[:, :7].mean(0), 2), ' edited', np.round(np.abs(ra_x - ra_tr)[:, :7].mean(0), 2))
```