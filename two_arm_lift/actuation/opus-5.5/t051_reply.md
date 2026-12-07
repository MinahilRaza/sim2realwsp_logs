HYPOTHESIS: Robot0's joint damping in the target environment is about half the training value, so robot0 moves too fast and overshoots, disturbing the pot during reach, grasp and hold.

Both helper functions do what I need. `jac_virtual(mode='V2')` gives the ideal law s*clip(pre) - K*v, applied outside the network. `jac_virtual_V1` gives clip(s*pre - K*v), the best that any in-network edit of this kind can reach. I will now split A's metric floor on target and training states at kd = 7.07 and 14.14 into:
- the ideal V2 law;
- the in-network V1 law;
- A itself;
- A with only the 14 units frozen and no compensation (`A_freeze_only` if it is already built, otherwise rebuilt with s=1, K=0).

If V1 is close to A and far above V2, the clipping limit dominates the floor. If A is well above V1, the frozen units are the main cost.

```python
AF = build_A(s=1.0, K=0.0)   # freeze/relay structure only, no compensation (relay columns get weight 0)
rows = {}
for lab_, OB in [('target', OBS_free_tg), ('train', OBS_free_tr)]:
    Mref = closed_loop_M(*JC[(lab_, 'orig')], kd=14.14)
    variants = {
        'V2 ideal (outside net)': jac_virtual(OB, s=0.87, K=2.0, mode='V2'),
        'V1 best in-net':         jac_virtual_V1(OB, 0.87, 2.0),
        'A (saved)':              jac_robot0(build_A(), OB)[:3],
        'freeze only (s1,K0)':    jac_robot0(AF, OB)[:3],
        'orig':                   JC[(lab_, 'orig')],
    }
    for nm, Jx in variants.items():
        vals = [np.median(mdist_qv(closed_loop_M(*Jx, kd=kd_), Mref, 8)) for kd_ in (7.07, 8.5, 14.14)]
        print('%-7s %-24s kd7.07 %.3f  kd8.5 %.3f  kd14.14 %.3f' % (lab_, nm, *vals))
```