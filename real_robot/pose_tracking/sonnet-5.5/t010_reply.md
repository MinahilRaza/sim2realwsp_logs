HYPOTHESIS: The real arm command path adds delay and dynamics the policy was not trained for (SDK dead time, 10 Hz lookahead trajectories, a 46 Hz loop), so the policy's feedback loop oscillates or fails to settle.

The loop runs at about 21.9 ms per step instead of 20 ms, arm commands go out about every 109 ms, and the hold gate never latched in any target rollout. Next I will summarise fingertip distance, speed and error direction late in each target rollout and compare with the same goals in training, including how often the hold gate was active there. A large spread of the error around its mean would indicate an oscillation, while a stable non-zero mean error would indicate a bias in observation or actuation.

```python
S = OBS_FIELDS
def dist_speed(D, i):
    n = D['length'][i]
    o = D['obs'][i,:n]
    err = o[:, S['hist5_err5']]/5
    v = o[:, S['hist5_tip_vel']]
    return np.linalg.norm(err,axis=1), np.linalg.norm(v,axis=1), err
def summ(D,i,label):
    d,v,e = dist_speed(D,i)
    n=len(d); late = slice(max(0,n-100), n)
    sp = ' '.join(f"{d[k]:.2f}" for k in range(0,n,25))
    print(label, i, D['goal_id'][i], f"n={n} d0 {d[0]:.2f} dmin {d.min():.3f} late: d {d[late].mean():.3f} [{d[late].min():.3f},{d[late].max():.3f}] v {v[late].mean():.3f}/{v[late].max():.2f} err {np.round(e[late].mean(0),3)} std {np.round(e[late].std(0),3)}")
    print('     d every 0.5s:', sp[:200])
print('train hold: frac', np.nanmean(tr['hold_held']), 'rollouts with hold', sum(tr['hold_held'][i].any() for i in range(100)), 'success', tr['success'].sum())
for i in range(4): summ(tr,i,'TRAIN')
for i in range(20): summ(tg,i,'TARG')
```