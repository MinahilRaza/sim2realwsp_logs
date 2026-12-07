HYPOTHESIS: Robot0's joint damping in the target environment is about half the training value, so robot0 moves too fast and overshoots, disturbing the pot during reach, grasp and hold.

The normalisation constants are restored, and `build_A()` rebuilds the saved edit exactly, so the kernel state is consistent and the audit replay will match. Next I compare the original policy and A at K = 1.5, 2.0 and 2.5, using the 8-step closed-loop dynamics metric (distance from the original policy on the training plant; lower is better). I evaluate across plant dampings kd = 5.7-14.1 on target and training free-motion states. I expect A at K=2.0 to cut the metric clearly at kd 5.7-8.5 and to cost little at 14.14. I also expect the best K to rise as kd falls; that would show the correction tracks the physics rather than a tuned constant.

```python
cands = {'orig': W, 'A K2.0': build_A(K=2.0), 'A K1.5': build_A(K=1.5), 'A K2.5': build_A(K=2.5)}
kd_list = [5.66, 7.07, 8.5, 10.6, 14.14]
for lab_, OB in [('target', OBS_free_tg), ('train', OBS_free_tr)]:
    Mref = closed_loop_M(*JC[(lab_, 'orig')], kd=14.14)
    print(lab_, 'states n=', len(OB))
    for nm, Wx in cands.items():
        Jx = JC[(lab_, 'orig')] if nm == 'orig' else jac_robot0(Wx, OB)[:3]
        vals = [np.median(mdist_qv(closed_loop_M(*Jx, kd=kd_), Mref, 8)) for kd_ in kd_list]
        print('  %-8s' % nm, ' '.join('kd%.2f: %.3f' % (k_, v_) for k_, v_ in zip(kd_list, vals)))
```