HYPOTHESIS: The target carton is a scaled-down carton (origin 1.9 cm lower, top about 3.8 cm lower, narrower); the policy has no real height set point for closing — while aligned it keeps descending at all heights and its gripper command depends only weakly on height above the carton (about -0.17 per +2 cm of relative z) — so the height at which the fingers meet the carton is fixed by the timing of the learned approach (about 5.6 cm above the origin), which is the gable of the short carton.

The aligned-state profiles confirm it: with the hand aligned, the commanded vertical motion is downward (-15 mm per step) at every height from 0 to 10 cm above the carton origin, and the gripper output changes only from +0.65 to +0.08 over that range; the dependence is carried by relative z (-0.17 per +2 cm) and partly cancelled by carton z (+0.10 per +2 cm). So the contact height comes out of the event sequence, not out of a height threshold. The next link I need is the lift decision: what makes the arm stop descending and start lifting after the fingers close (in target failures it lifts while pinching the gable; in target successes it reopens and keeps descending). I will find the lift onset in each training episode and patch input groups between just-before and just-after states, for the joint-1 and joint-3 actions and the gripper.

```python
def lift_onset(obs, fc):
    out = []
    for e in range(obs.shape[0]):
        o = raw_out(W, obs[e])
        t0 = -1
        for t in range(fc[e], 480):
            if (o[t:t + 3, 1] < 0).all() and (o[t:t + 3, 3] < 0).all():
                t0 = t; break
        out.append(t0)
    return np.array(out)
lo_tr = lift_onset(obs_tr, fc_tr); lo_tg = lift_onset(obs_tg, fc_tg)
print('train lift onset - first close: median', np.median(lo_tr - fc_tr), 'pcts', np.percentile(lo_tr - fc_tr, [10, 25, 75, 90]))
print('target lift onset - first close:', (lo_tg - fc_tg))
def patch_generic(obs, tA, tB, outs=(1, 3, 5, 7)):
    es = [e for e in range(obs.shape[0]) if tA[e] > 5 and tB[e] > 5]
    A = np.array([obs[e, tA[e]] for e in es]); B = np.array([obs[e, tB[e]] for e in es])
    oA = raw_out(W, A); oB = raw_out(W, B)
    print('  base A', oA[:, outs].mean(0).round(2), ' base B', oB[:, outs].mean(0).round(2), 'n', len(es))
    for g, sl in groups.items():
        A2 = A.copy(); A2[:, sl] = B[:, sl]; B2 = B.copy(); B2[:, sl] = A[:, sl]
        a2 = raw_out(W, A2); b2 = raw_out(W, B2)
        print(f'   {g:18s} A<-B d: {(a2 - oA)[:, outs].mean(0).round(2)} | B<-A d: {(b2 - oB)[:, outs].mean(0).round(2)}')
print('TRAIN lift onset patch: A = onset-3, B = onset+1; outputs a1, a3, a5, grip')
patch_generic(obs_tr, lo_tr - 3, lo_tr + 1)
# state description at lift onset in train
S = np.array([obs_tr[e, lo_tr[e]] for e in range(100)])
print('train at lift onset: eefz-milkz', np.percentile(S[:, 51] - S[:, 9], [5, 50, 95]).round(3), 'relz', np.percentile(S[:, 2], [5, 50, 95]).round(3), 'q0', np.percentile(S[:, 60], [5, 50, 95]).round(3), 'q1', np.percentile(S[:, 61], [5, 50, 95]).round(3), 'tilt', np.percentile(tilt(S[:, 10:14]), [5, 50, 95]).round(1), 'qvel0', np.percentile(S[:, 62], [5, 50, 95]).round(3))
S = np.array([obs_tg[e, lo_tg[e]] for e in range(20)])
print('target at lift onset: eefz-milkz', (S[:, 51] - S[:, 9]).round(3), 'relz', S[:, 2].round(3), 'q0', S[:, 60].round(3), 'tilt', tilt(S[:, 10:14]).round(1), 'succ', tg['success'].astype(int))
```