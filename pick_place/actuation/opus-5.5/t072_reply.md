HYPOTHESIS: The target environment adds a ~2-step action delay and a joint servo that responds about half as strongly per step. This miscalibrates the policy's joint_vel cues. More importantly, it destabilises the policy's hover loop for the gripper: in train, a7 dithers to hold the fingers at ~60–70 mm while the hand descends from rel z ~12 cm, and with a 2-step delay that relay loop overshoots to ~45 mm above the carton.

The traces of the remaining high closures show this directly. In each case a7 turns positive once the hand is laterally aligned (lateral 0.2–1 cm) at rel z 9–12 cm, exactly as in train (train ep 6 onset at rel z 12.1 cm). The 4–6-step pulse then runs the fingers to ~45 mm before the delayed reversal lands. In train the same onset leads to a slow, dithered close that completes at rel z ~5 cm. So the root problem for the gripper is the delayed relay loop, which the finger-position predictor (τ = delay = 0.1 s) partially compensates. The joint_vel rescale keeps a7 negative while the arm is still moving. Before committing, I want to know how each part contributes and how sensitive the result is to plant variation. I will run the closure probe for orig, the predictor alone, vel ×1.2/×1.4 alone, and both with the predictor. Plants are target stiffness at delays 1/2/3 and a half-way stiffness (JM interpolated 50% toward train) with delay 2. A candidate that is good across these plants, not just the nominal one, is the robust choice.

```python
JM_mid = 0.5 * (JM_tg + JM_tr)
plants_c = OrderedDict([('tg d2', (JM_tg, 2, 'tg')), ('tg d1', (JM_tg, 1, 'tg')), ('tg d3', (JM_tg, 3, 'tg')), ('mid d2', (JM_mid, 2, 'tg'))])
QP_only = add_qpos_predictor(W, 0.1)
C6 = OrderedDict([('orig', W), ('QP only', QP_only), ('vel1.2', make_edit({'joint_vel': 1.2})), ('vel1.2+QP', add_qpos_predictor(make_edit({'joint_vel': 1.2}), 0.1)),
                  ('vel1.4', V14), ('vel1.4+QP', QP)])
print('cell = good/high/offset/none first closures (of 100)')
print('%-11s' % '' + ''.join('%-18s' % p for p in plants_c))
for k, Wd_ in C6.items():
    cells = []
    for pl in plants_c.values():
        cnt, ms, _ = closure_summary(Wd_, *pl)
        cells.append('%2d/%2d/%2d/%2d' % (cnt['good'], cnt['high'], cnt['offset'], cnt['none']))
    print('%-11s' % k + ''.join('%-18s' % c_ for c_ in cells))
```