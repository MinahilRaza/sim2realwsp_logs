HYPOTHESIS: Robot0's joint damping in the target environment is about half the training value (fitted kd about 7-8.5 instead of 14.1), so robot0 moves too fast and overshoots, disturbing the pot during reach, grasp and hold.

The tools are confirmed. `build_A` realises -K*v_j exactly through near-linear tanh relays. `eval_cand`'s closed-loop metric compares 8-step linearised robot0 joint dynamics (policy plus plant) against the original policy on the training plant. My fitted target kd ranged from 7.2 to 8.5 rather than exactly 7.07, and the scored episodes may differ somewhat, so the fix should not depend on one exact damping value. I will compute this metric for the original policy, A (K=2), and two other strengths (K=1.5 and K=2.5). I will use plant damping kd = 5.7, 7.07, 8.5, 10.6 and 14.14 (training), on target and training free-motion states. A robust fix should beat the original across the 5.7-10.6 range and stay close to the reference at 14.14. If A only helps near kd = 7.07, I would need to retune K.

```python
cands = {'orig': W, 'A K2.0': build_A(K=2.0), 'A K1.5': build_A(K=1.5), 'A K2.5': build_A(K=2.5)}
kd_list = [5.66, 7.07, 8.5, 10.6, 14.14]
for lab_, OB in [('target', OBS_free_tg), ('train', OBS_free_tr)]:
    Mref = closed_loop_M(*JC[(lab_, 'orig')], kd=14.14)
    print(lab_, 'states n=', len(OB) if hasattr(OB, '__len__') else '?')
    for nm, Wx in cands.items():
        Jx = JC[(lab_, 'orig')] if nm == 'orig' else jac_robot0(Wx, OB)[:3]
        vals = [np.median(mdist_qv(closed_loop_M(*Jx, kd=kd_), Mref, 8)) for kd_ in kd_list]
        print('  %-8s' % nm, ' '.join('kd%.2f: %.3f' % (k_, v_) for k_, v_ in zip(kd_list, vals)))
```