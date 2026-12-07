HYPOTHESIS: The 2-step action latency and the softer servo (kp 50→25, kd 14→10) make the policy's joint-velocity feedback too strong for the target arm, mostly on joints 2–6. That gives lightly damped oscillation, slower posture correction and more saturated commands, which redistribute motion among joints so the arm drifts in its null space and stalls at the latch. Reading joints 2–6 velocities at half strength restores near-training closed-loop dynamics.

Candidate A (velocity inputs of joints 2–6 read at ×0.5) improves damping and posture time constants in every plant tested: target 0.81/0.91 and τ70 vs original 0.90/0.98 and τ79, with the training reference at 0.79/τ65. It does the same in the delay 1/3 and kp 20/35 variants, and stays stable in the training plant (0.76/0.86). The gripper side effect is ~7 mm narrower equilibrium, versus ~20 mm for the all-joint version. Arm-action changes are moderate in reach/turn (~0.05–0.1) and negligible once the door is open. One mechanism I haven't quantified is that the target turn shows much more saturation (j2 36% vs 6%, j3 70% vs 36%, j5 18% vs 4%). Saturated joints cannot keep the policy's intended ratio of joint motions, which is a plausible direct cause of null-space drift. Next I'll measure how often the original vs edited policies saturate on recorded turn and reach states in both environments. I'll also measure how much of the pre-clip output is velocity-driven at saturated steps, to see whether the velocity edit also relieves saturation.

```python
def sat_stats(W_,D,eps,phase):
    O=D['obs'][eps]; pmk=phase_mask(O)[phase]; X=O[pmk]
    out=policy_forward(W_,X)[5]
    X0=X.copy(); X0[:,vel]=0; X0[:,acc]=0
    out0=policy_forward(W_,X0)[5]
    sat=(np.abs(out)>=1); 
    velpart=np.abs(out-out0)
    return (sat[:,:7].mean(0).round(2), velpart[:,:7].mean(0).round(2))
WA=variant([2,3,4,5,6],[])
for phase in ['turn','reach']:
    for name,D,eps in [('train',tr,okeps),('tg succ',tg,succ),('tg fail',tg,fails)]:
        so,vo=sat_stats(Worig,D,eps,phase); sa_,va=sat_stats(WA,D,eps,phase); sc,vc=sat_stats(WF1,D,eps,phase)
        print(f'{phase:5s} {name:8s} sat orig {so} | A {sa_} | C {sc}')
        print(f'{"":14s} |vel-driven part| orig {vo} | A {va}')
```