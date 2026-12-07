HYPOTHESIS: Robot0's gripper is force-limited in the target environment (fingers about 1.8x slower). The policy uses robot0's finger velocity as a "gripper busy, hold the arm" signal, so the slower target fingers under-signal "busy" and robot0 lifts during closing before it has clamped the handle.

A's approach-phase change is mostly a robot0 joint-3 (upper-arm rotation) command shift while the fingers are opening (mean |Δa| about 0.43). The regression predicts only about 0.5 mm/step of extra lateral grip-site motion and almost no vertical change, so it is a small sideways drift that the closed-loop reach corrects. It looks the same in the target (steps 5-15) as in training (steps 0-10), which is consistent with A making target opening look like training opening. During closing (steps 30-60), A lowers robot0's predicted rise from +0.61 to +0.38 mm/step, as intended. The decisive offline check is whether A restores the training-level lift inhibition in the critical late-closing states. These are steps where robot0's gap is between 0.025 and 0.050 and still closing, with arm momentum frozen. If A's target distribution matches the original policy on training states, the cause is fully addressed. If it stays between, A is only a partial fix. I will compare these distributions, then save A as the working edit and back it up.

```python
def late_closing_states(d, eps):
    S=[]
    for e in eps:
        O=d['obs'][e]; P=d['phases'][e]
        for t in range(20,300):
            gap=O[t,65]-O[t,66]
            if 0.025<gap<0.05 and O[t,67]< -0.01 and O[t,2]-0.8<0.09:
                o=O[t].copy()
                # freeze momentum: use robot0 joint vel/acc from 5 steps earlier (before any lift could start)
                o[40:54]=O[max(t-5,0),40:54]; S.append(o)
    return np.array(S)
Ltr=late_closing_states(tr,range(100)); Ltg=late_closing_states(tg,range(20))
for nm,S,Wx in [('train orig',Ltr,Worig),('train A',Ltr,WA),('target orig',Ltg,Worig),('target A',Ltg,WA),('target F',Ltg,WF)]:
    l0=lift_intent(policy_act(Wx,S))[0]
    print(f'{nm:12s} n {len(S):4d} L0 mean {l0.mean():+.2f} median {np.median(l0):+.2f} frac>+1 {np.mean(l0>1):.2f} frac>0 {np.mean(l0>0):.2f}')
```