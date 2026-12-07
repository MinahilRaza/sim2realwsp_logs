HYPOTHESIS: Robot0's gripper is force-limited in the target environment (fingers about 1.8x slower). The policy uses robot0's finger velocity in two ways:
- as a state-like "gripper busy, hold the arm" gate during closing, which the slower fingers under-drive, so robot0 lifts before clamping;
- as an integrating drive on robot0's joint 3 during opening, which the slower fingers already reproduce correctly.

My first selective criterion was flawed. Requiring a negative lift contribution kept 85 units that together carry 180% of A's lift gating, because it dropped the units that push the other way. A_sel therefore overshoots: target late-closing lift intent is -0.37, against the training reference of -0.04 and A's -0.03. It does cut the joint-3 drift from -0.25 to -0.08 rad and halves the training approach changes. The balanced split should not depend on the sign of the lift effect. Recalibrate every unit whose dominant role is the closing lift gate (|lift effect| ≥ |joint-3 effect|), and leave alone only the units whose dominant role is the opening joint-3 drive. That drive integrates velocity and is already correct in the target. If the joint-3-dominant units contribute little to the lift gate, this version (A2) should match the training reference like A, while removing most of the joint-3 drift.

```python
G2 = np.where(np.abs(eff_lift) >= np.abs(eff_j3))[0]
print('n units in G2', len(G2), ' lift effect covered %.2f'%(eff_lift[G2].sum()/eff_lift.sum()), ' joint3 effect covered %.2f'%(eff_j3[G2].sum()/eff_j3.sum()))
WA2 = scale_inputs_units(Worig,[67,68],1.8,G2)
for nm,S,Wx in [('train orig',Ltr,Worig),('train A2',Ltr,WA2),('target orig',Ltg,Worig),('target A',Ltg,WA),('target A2',Ltg,WA2)]:
    l0=lift_intent(policy_act(Wx,S))[0]
    print(f'{nm:12s} late-closing L0 mean {l0.mean():+.2f} median {np.median(l0):+.2f} frac>0 {np.mean(l0>0):.2f} frac>1 {np.mean(l0>1):.2f}')
for nm,d,eps in [('train',tr,range(100)),('target',tg,range(20))]:
    do=joint_drift(Worig,d,eps); d2=joint_drift(WA2,d,eps)
    print(nm,'A2 - orig joint displacement 0-25 mean', (d2-do).mean(0).round(3), ' max|.| ', np.abs(d2-do).max(0).round(3))
fz2=frozen_window_sums(tg,range(20),[('A2',WA2)]); print('target shift-failure windows pos (orig 1.90, A 0.78):', fz2[fz2.ep.isin([13,14,15,17,18,19])].pos_A2.mean().round(2), ' successes 0-9:', fz2[fz2.ep<10].pos_A2.mean().round(2))
print('train', action_change(WA2,tr,range(100))); print('target', action_change(WA2,tg,range(20)))
```