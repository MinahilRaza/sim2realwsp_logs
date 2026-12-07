HYPOTHESIS: Robot0's joint damping in the target environment is about half the training value, so robot0 moves too fast and overshoots, disturbing the pot during reach, grasp and hold.

This is the most failure-relevant offline check so far, and A passes it. It starts from the 193 recorded states in the 10 target failures where robot0 was 5-12 cm from its handle before grasping. Over the next 15 steps, A cuts robot0's deviation from what the training-environment policy would do from 1.82 to 0.59 cm, i.e. by 68%. It lowers the peak joint speed from 0.273 to 0.232 rad/s (reference 0.167) and brings the 90th-percentile overshoot from 8.82 to 8.43 cm (reference 8.32). K=2.5 is only marginally better (0.54 cm), so K=2 stays.

One phase remains unchecked: the hold. With robot0 nearly still while holding the pot, A only scales unsaturated commands by 0.87, plus the small freeze residual. That could slightly weaken the torque supporting the pot. I will measure the signed mean change of robot0's arm commands while both grippers hold the lifted pot, and compare it with how much those commands vary naturally in that phase. If the shift is small against that variation, the policy's own feedback on pot height will absorb it. If it is systematic and large on the lifting joints (1 and 3), I would need s closer to 1 for the hold.

```python
for D, nm in [(tg, 'target'), (tr, 'train')]:
    o = D['obs']; ph = D['phases']
    hold = ph[..., 2] & ph[..., 3] & ph[..., 4]
    po = np.clip(pre_out(Wo, o), -1, 1)[..., :7]; pa = np.clip(pre_out(A_, o), -1, 1)[..., :7]
    dlt = (pa - po)[hold]; sd = po[hold].std(0); vv = np.abs(o[..., vsl][hold]).mean(0)
    print('%-6s hold steps %d | mean signed change %s' % (nm, hold.sum(), np.round(dlt.mean(0), 3)))
    print('        std of orig cmd in hold   %s | mean|v| %s' % (np.round(sd, 3), np.round(vv, 3)))
    print('        mean|change| / std         %s' % np.round(np.abs(dlt).mean(0)/sd, 2))
with open('/work/notes.md', 'a') as f:
    f.write('''
- Nonlinear per-joint model (PJ fits) validation (run 62): 15-step eef err train 2.1 cm, target 3.5 cm vs plant gap 5.4 cm (moderate).
- From step-0 states (100 seeds, 40 steps; run 63/64): path dist to ref orig 4.46, A K2 2.72, A s1 2.99, C.87 4.32, A K2.5 2.50, K3 2.42 cm; train-plant cost A K2 1.15, K2.5 1.38, K3 1.60. Peak speed 0.29 for all (saturated commands; not fixable in-net).
- From near-handle target states (run 65, failures, 193 starts, 15 steps): path dist to ref orig 1.82 -> A 0.59 cm (K2.5 0.54); peak|v| 0.273 -> 0.232 (ref 0.167); overshoot p90 8.82 -> 8.43 (ref 8.32).
- Decision: keep A (s=0.87, K=2.0, physically derived); higher K only marginal and costs more in train.
''')
```