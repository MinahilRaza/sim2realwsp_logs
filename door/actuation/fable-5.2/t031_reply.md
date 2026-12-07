HYPOTHESIS: All 8 action channels are applied 2 steps late and the arm joints track with kp about 30 instead of 50; with only 60% of the training force on the unsaturated load-carrying joints (above all the base joint 0) the gripper cannot keep pushing the handle along its arc, the posture reaches the end of the policy's posture schedule while the handle is still near 1.09 rad, and it ends in a friction-locked stall; the delay additionally leaves the wrist velocity loops marginal, which limits where gain can be restored.

The three offline checks come out as stated for the final candidate. Delivered force on joints 0, 2 and 5 in the recorded target turn states rises from 0.63, 0.78 and 0.61 of training to 0.80, 0.92 and 0.74, and at the stall states joints 0 and 5 go from 0.70 and 1.00 to 1.07 and 1.42 (training equivalent 1.16 and 1.66). Command signs are preserved (flip fractions of 0.7% or less in every phase) and the gripper row changes by 0.02 or less on average. In the delayed loop the velocity-type root is at or below the recorded target in all four phases (0.93, 0.90, 0.90, 0.87 against 0.94, 0.96, 0.95, 0.88), with the position-type root slightly up in approach and turn (90th percentile 0.99 and 1.05). In the training plant the edit strengthens the period-2 chatter (90th percentile 1.11-1.15 to 1.29-1.40), so I expect some cost in the training environment. Before saving I want one more piece of direct evidence for the force argument: from the recorded joint velocities and commands I can compute the external load each joint is working against during the turn, in both environments, and compare it with the capacity of the target controller. If the load on joint 0 is close to what its unscaled command can deliver in target, the deficit is demonstrated from data.

```python
# external load per joint during the turn, from the one-step response: v[t+1] = A v[t] + B u[t] - B*load_cmd  => load_cmd = u - (v[t+1] - A v[t]) / B  (action units)
def joint_loads(D, eps, PL, delay, lo=0.3, hi=1.0, t_max=500):
    out_load, out_cmd, out_v = [], [], []
    for e in eps:
        o = D['obs'][e]; a = D['actions'][e, :, :7]; v = o[:, 35:42]
        for t in range(max(delay, 1), 499):
            if lo < o[t, 13] < hi and o[t, 6] < 0.1 and t < t_max:
                u = a[t - delay]
                load = u - (v[t + 1] - PL['A'] * v[t]) / PL['B']
                out_load.append(load * PL['kp'] * 0.05); out_cmd.append(u * PL['kp'] * 0.05); out_v.append(v[t])
    return np.array(out_load), np.array(out_cmd), np.array(out_v)

print('Turn phase (handle 0.3-1.0): mean external load per joint in acceleration units (command needed just to hold), mean command delivered, mean velocity')
for label, D, eps, PL, d in (('train (same 18 eps)', tr, succ_tg + fail_tg, PL_TR, 0), ('target success', tg, succ_tg, PL_TG, 2), ('target failure', tg, fail_tg, PL_TG, 2)):
    L, C, V = joint_loads(D, eps, PL, d)
    print(f'{label:20s} load {L.mean(0).round(2)}\n{"":20s} cmd  {C.mean(0).round(2)}\n{"":20s} vel  {V.mean(0).round(3)}   capacity at |a|=1: {PL["kp"] * 0.05:.2f}')
print('\nBy handle-angle bin, joint 0 / joint 2 / joint 3 / joint 5 load (accel units)')
for label, D, eps, PL, d in (('train', tr, succ_tg + fail_tg, PL_TR, 0), ('target success', tg, succ_tg, PL_TG, 2), ('target failure', tg, fail_tg, PL_TG, 2)):
    s = []
    for lo, hi in ((0.2, 0.5), (0.5, 0.8), (0.8, 1.0), (1.0, 1.1)):
        L, C, V = joint_loads(D, eps, PL, d, lo, hi, t_max=280)
        s.append('[%.1f-%.1f] load j0 %.2f j1 %.2f j2 %.2f j3 %.2f j5 %.2f | cmd j0 %.2f' % (lo, hi, *L.mean(0)[[0, 1, 2, 3, 5]], C.mean(0)[0]) if len(L) else 'n/a')
    print(f'{label:15s}', '\n                '.join(s))
```