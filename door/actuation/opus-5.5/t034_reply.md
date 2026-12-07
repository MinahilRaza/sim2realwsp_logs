HYPOTHESIS: The 2-step action latency and the softer servo (kp 50→25, kd 14→10) make the policy's joint-velocity/acceleration feedback too strong for the target, so the arm oscillates, posture correction slows, the arm drifts in its null space, and it stalls at the latch. Reading joint motion at ~half strength restores the training dynamics; the open question is whether the gripper side effect is material.

A sign-integrator with 0.25 per policy step reproduces free-phase finger widths well (r 0.90, MAE 1.3 mm), so the remembered gripper model holds as an approximation. The "first crossing of 0" metric was useless, because the integrator flickers near zero during the approach for all variants, including the original. A better comparison is the integrator's average state and the predicted finger width through the phases on training trajectories (orig vs F1 variants), alongside the observed width. If F1's predicted closure in the turn phase is only modestly ahead of the original's and doesn't close in the reach phase, the side effect is minor timing. Restricting the scaling to joints 1–6 (F1c) would cut the shift to about a third (turn mean 0.155 vs 0.04).

```python
def integ_profile(W_,D,eps,step=0.25):
    O=D['obs'][eps]; X=O.reshape(-1,64); a7=np.clip(policy_forward(W_,X)[5][:,7],-1,1).reshape(O.shape[0],-1)
    C=grip_integrate(a7,step); pw=np.clip(0.04*(1-C),0,0.08)
    hq=np.abs(O[:,:,13]); hin=O[:,:,6]; res={}
    bins=[('reach',(hq<0.05)&(hin<0.05)),('hq.05-.5',(hq>=0.05)&(hq<0.5)&(hin<0.1)),('hq.5-.9',(hq>=0.5)&(hq<0.9)&(hin<0.1)),('hq.9+',(hq>=0.9)&(hin<0.1)),('pull',(hin>=0.1)&(hin<0.3))]
    for k,mk in bins: res[k]=round(float(pw[mk].mean()),4)
    return res
obsw={}
O=tr['obs'][okeps[:60]]; hq=np.abs(O[:,:,13]); hin=O[:,:,6]; w=O[:,:,60]-O[:,:,61]
for k,mk in [('reach',(hq<0.05)&(hin<0.05)),('hq.05-.5',(hq>=0.05)&(hq<0.5)&(hin<0.1)),('hq.5-.9',(hq>=0.5)&(hq<0.9)&(hin<0.1)),('hq.9+',(hq>=0.9)&(hin<0.1)),('pull',(hin>=0.1)&(hin<0.3))]:
    obsw[k]=round(float(w[mk].mean()),4)
print('observed width train      ',obsw)
for nm,W_ in [('orig',Worig),('F1 vel+acc',WF1),('F1b vel only',WF1b),('F1c vel j1-6',WF1c)]:
    print(f'{nm:14s} predicted width',integ_profile(W_,tr,okeps[:60]))
```