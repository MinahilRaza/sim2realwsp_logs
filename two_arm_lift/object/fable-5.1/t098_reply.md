HYPOTHESIS: The target pot body is ~1.2x larger (handles 2.8 cm higher, 1.4 cm further out); the policy's feed-forward descent brings the fingertips onto the top of the handle loop earlier (while the down command is still strong) and further inboard than in training, where the hand wedges instead of sliding onto the bar as it does in training.

The saved candidate 2 parameters are recovered exactly: K=400, band (−3.8, −1.0) cm, Kv=200 with vthr=0.012 m/s (0.6 mm/step), Kp=300, lift_thr=0.92, G=4. I will rebuild candidate 3 with these parameters plus the gripper-open units, and then verify that its gate differs from candidate 2 only at states where the finger qpos is below the 0.030 threshold (t=0 bursts, closed-finger states), and report the gate-on counts in both environments.

```python
W3 = build_float2(d0_saved, d1_saved, vthr=0.012)
# sanity: W3 equals Wcur except for the Q units and gate rows/biases
for n in NAMES:
    dmask = np.abs(W3[n]-Wcur[n])>0
    print(n, 'differing entries', int(dmask.sum()), end='; ')
print()
g0_tg3, g1_tg3 = gate_act(O_tg, W3); g0_tr3, g1_tr3 = gate_act(O_tr, W3)
print('target gate-on steps cand2 vs cand3 (arm0 | arm1):', int((g0_tg>0).sum()), int((g0_tg3>0).sum()), '|', int((g1_tg>0).sum()), int((g1_tg3>0).sum()))
print('train  gate-on steps cand2 vs cand3 (arm0 | arm1):', int((g0_tr>0).sum()), int((g0_tr3>0).sum()), '|', int((g1_tr>0).sum()), int((g1_tr3>0).sum()))
for lab,ga,gb,O in (('tg0',g0_tg,g0_tg3,O_tg),('tg1',g1_tg,g1_tg3,O_tg),('tr0',g0_tr,g0_tr3,O_tr),('tr1',g1_tr,g1_tr3,O_tr)):
    diff = (ga>0)!=(gb>0); idx_ = np.argwhere(diff); col = 65 if lab.endswith('0') else 115
    gqv = O[idx_[:,0],idx_[:,1],col] if len(idx_) else np.array([])
    print(lab, 'n differ', len(idx_), 'new-on-only', int(((gb>0)&~(ga>0)).sum()), 'gq range at diffs', np.round([gqv.min(),gqv.max()],4) if len(idx_) else '', 'episodes', sorted(set(idx_[:,0].tolist()))[:12], 'steps', sorted(set(idx_[:,1].tolist()))[:12])
```