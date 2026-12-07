HYPOTHESIS: Robot0's gripper is force-limited in the target environment (fingers about 1.8x slower). The policy gates robot0's lift on robot0's finger velocity through a distributed set of first-layer units, so the slower closing under-inhibits the lift and robot0 rises off its handle before clamping.

Patching first-layer units one at a time shows the finger-velocity → lift inhibition is spread over many units. The largest single contribution is only -0.054 of a total of about -0.35 mm/step (top 12 units: -0.35, and some units push the other way). So a unit-level gain edit on a few units would not capture the pathway. The input-level recalibration (A) acts on exactly the physical quantity that changed and covers all units consistently. The remaining question is how much premature lift A really leaves in closed loop. The recorded target states already contain upward arm joint velocities that the original policy's early lift created, and these feed back into the lift. So for the worst windows (seeds 65, 72, 11, 79, 56) I will recompute the lift intent with robot0's joint velocities and accelerations reset to their values at the start of the closing window. This removes the self-reinforcement. If A then holds robot0's lift near zero until the fingers stop, A addresses the cause. If not, it needs a complement.

```python
wins = {e:(t0,t1) for e,t0,t1 in closing_windows(tg,range(20))}
for e in [15,17,10,19,14]:
    t0,t1=wins[e]; O=tg['obs'][e,t0:t1+3].copy()
    Oz=O.copy(); Oz[:,40:54]=O[0,40:54]   # freeze robot0 joint vel/acc at window start
    lo=lift_intent(policy_act(Worig,O))[0]; la_=lift_intent(policy_act(WA,O))[0]
    loz=lift_intent(policy_act(Worig,Oz))[0]; laz=lift_intent(policy_act(WA,Oz))[0]
    print('seed',seeds[e],'window',t0,t1)
    for k in range(0,len(O),2):
        print(f'   t{t0+k:3d} gap {O[k,65]-O[k,66]:.3f} v {O[k,67]:+.3f} | rec: L0o {lo[k]:+.2f} L0A {la_[k]:+.2f} | frozen-vel: L0o {loz[k]:+.2f} L0A {laz[k]:+.2f}')
```