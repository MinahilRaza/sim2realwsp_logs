HYPOTHESIS: Robot0's gripper is force-limited in the target environment, so it closes about 2x slower. The policy's lift is gated only weakly on robot0's finger closure, so it lifts while robot0's fingers are still half open.

The regression gives a usable lift readout. Vertical grip-site motion is explained with R² ≈ 0.75 (robot0) and 0.70 (robot1), driven mainly by the shoulder (joint 2) and elbow (joint 4) commands. Robot0's finger inputs are normalised with mean ≈ ±0.017 m and std ≈ 0.009 m for position, and std 0.014 m/s for velocity. So a half-open finger (0.025 m) differs from a closed-on-handle finger (0.011 m) by only about 1.5 normalised units. Now the causal test. At states around the grasp in training and target episodes, I will replace only robot0's finger inputs: positions swept from fully open (0.04) to closed on the handle (0.011), velocity zero. I will record the policy's lift intent for each arm and its robot0 gripper command. If the lift intent barely changes as robot0's fingers open, the lift is not gated on robot0's grasp, which explains the failure.

```python
B0z=B0[:7,2]; B1z=B1[:7,2]
print('B0z',(B0z*1000).round(3),'B1z',(B1z*1000).round(3))
W=current_weights()
def lift_intent(act): return (act[...,0:7]@B0z)*1000, (act[...,8:15]@B1z)*1000  # mm/step
def with_r0_fingers(obs, q, v=0.0):
    o=obs.copy(); o[...,65]=q; o[...,66]=-q; o[...,67]=v; o[...,68]=-v; return o
# states: for each train episode, the 6 steps before lift onset (pot rises) where both arms near handles
def grasp_states(d, eps):
    S=[]
    for e in eps:
        lf=d['phase_first_step'][e,4]
        if lf>5: S.append(d['obs'][e,lf-6:lf+2])
    return np.concatenate(S)
S_tr=grasp_states(tr,range(100)); S_tg=grasp_states(tg,range(20))
for nm,S in [('train',S_tr),('target',S_tg)]:
    print(nm, 'n states', len(S), 'actual gap0 mean', (S[:,65]-S[:,66]).mean().round(4))
    for q in [0.040,0.035,0.030,0.025,0.020,0.015,0.011]:
        a=policy_act(W, with_r0_fingers(S,q))
        l0,l1=lift_intent(a)
        print(f'  q0={q:.3f}  lift0 {l0.mean():+.2f} lift1 {l1.mean():+.2f} mm/step   a7 {a[:,7].mean():+.2f}  frac a7>0 {(a[:,7]>0).mean():.2f}')
```