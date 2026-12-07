HYPOTHESIS: The 2-step action delay pushes the policy's feedback loops past their stability limit: the arm's lateral and wrist position loops (joint 2 worst, then 4, 6 and 0) and possibly the gripper's own open/close loop turn their harmless step-to-step chatter into slow oscillations of 6 to 14 steps, which close the gripper too early during descent and open it for many consecutive steps during the hold.

The per-joint analysis sharpens the picture. Under the target response the own-loop critical gain factor of joint 2 is about 1.0 (unstable in 57 to 64 percent of target states), joints 4 and 6 sit at 1.4 to 1.7, joint 0 at 1.7 to 2.1, joint 5 at 2.6 to 3.4, and joints 1 and 3 at 3.7 or more, so the load-carrying joints 1 and 3 keep a comfortable margin and need no change. Compared with the training response the margins of joints 0, 2, 4 and 6 shrink by factors of roughly 0.5 to 0.8, and the dead-time rule gives 0.55 for preserving gain times dead time, so a factor near 0.55 on those joints is supported by two independent arguments. One thing is still unexplained: in the hold the mean run of consecutive gripper-open commands is 3.5 steps in the target against 1.05 in training even in episodes with modest arm motion, which could be the gripper's own delayed loop and not the arm. I need to know, because an arm-only fix would then leave the grip loosening. I will measure how the fingers respond to the gripper command (whether only its sign matters), then run counterfactual forward passes on hold-phase target observations: freeze the gripper inputs, or freeze the arm velocity and acceleration inputs, at their episode means and see which one removes the long open runs.

```python
import numpy as np

# 1) finger response to gripper command: does magnitude matter or only the sign? (training, free closing before contact and during hold)
# finger velocity change vs command applied (training: a7_t acts during step t)
df_all, a_all = [], []
for e in range(100):
    gap = otr[e, :, 56] - otr[e, :, 57]
    dgap = gap[1:] - gap[:-1]
    m = (np.arange(499) > 20) & (gap[:-1] > 0.06) & (gap[:-1] < 0.0795)   # fingers free, not at the open stop
    df_all.append(dgap[m]); a_all.append(atr[e, :-1, 7][m])
df_all = np.concatenate(df_all); a_all = np.concatenate(a_all)
for lo, hi in [(-1.01, -0.5), (-0.5, -0.1), (-0.1, 0), (0, 0.1), (0.1, 0.5), (0.5, 1.01)]:
    m = (a_all > lo) & (a_all <= hi)
    print('train free fingers: a7 in (%.1f,%.1f]: n=%4d  mean gap change per step %+.5f' % (lo, hi, m.sum(), df_all[m].mean() if m.any() else np.nan))

# 2) hold-phase traces
def show_hold(o, a, e, t0, n=36):
    print('  t   a7    gap     fvel    v2      v4      v6   |a2    a4    a6')
    for t in range(t0, t0 + n):
        print('  %3d %+.2f %.4f %+.4f %+.3f %+.3f %+.3f | %+.2f %+.2f %+.2f' % (t, a[e, t, 7], o[e, t, 56] - o[e, t, 57], o[e, t, 58], o[e, t, 33], o[e, t, 35], o[e, t, 37], a[e, t, 2], a[e, t, 4], a[e, t, 6]))
print('\nTARGET ep 0 hold'); show_hold(otg, atg, 0, 300)
print('\nTRAIN ep 0 hold'); show_hold(otr, atr, 0, 300, n=16)

# 3) counterfactual forward passes on hold-phase observations: which inputs produce the open runs?
def open_run_stats(a7):
    r = run_lengths(a7 < 0)
    return (a7 < 0).mean(), (max(r) if r else 0), (np.mean(r) if r else 0)
def cf_hold(o, d, eps, freeze):
    res = []
    for e in eps:
        lifted = np.where(d['is_success'][e] > 0)[0]
        if len(lifted) < 150 or not d['success'][e]: continue
        seg = slice(lifted[0] + 20, 500)
        x = o[e, seg].copy()
        for s in freeze:
            x[:, s] = x[:, s].mean(0)
        res.append(open_run_stats(policy_act(W, x)[:, 7]))
    return np.mean(res, 0)
tests = [('recorded (nothing frozen)', []), ('gripper qpos+qvel frozen', [slice(56, 60)]), ('gripper qvel frozen', [slice(58, 60)]), ('joint vel frozen', [slice(31, 38)]),
         ('joint acc frozen', [slice(38, 45)]), ('joint vel+acc frozen', [slice(31, 45)]), ('joint pos/cos/sin/eef/quats frozen', [slice(10, 31), slice(45, 56)]),
         ('all arm state frozen (pos,vel,acc,eef)', [slice(10, 56)]), ('cube pos + g2c frozen', [slice(0, 3), slice(7, 10)])]
print('\nHold-phase a7 on recorded observations with input groups frozen at the episode mean: frac open, longest open run, mean open run')
for nm, fr in tests:
    print('  %-42s target: %s   train: %s' % (nm, np.round(cf_hold(otg, tg, range(20), fr), 2), np.round(cf_hold(otr, tr, range(20), fr), 2)))
# sensitivity of a7 at hold states
K7 = np.median([policy_gain(W, ob)[7] for ob in H_tg], 0)
print('\nmedian d a7 / d input at target hold states: gripper_qpos', K7[56:58].round(1), 'gripper_qvel', K7[58:60].round(1), '| joint_vel', K7[31:38].round(2), '| joint_acc', K7[38:45].round(3))
```