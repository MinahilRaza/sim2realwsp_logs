HYPOTHESIS: The target environment applies actions 2 control steps late and with a joint servo of about half stiffness (kp≈25, kd≈10). The latency makes the policy's fast velocity and wrist-posture feedback loops lightly damped (an ~8–9-step oscillation). The halved stiffness halves the torque per output, so the arm settles into load-dependent posture offsets during the lever turn and stalls before the latch releases.

The model maps the trade-off. Reading joint velocity/acc at half strength restores training-like damping (turn |λ| 0.79, reach 0.72, vs 0.90/0.86 now). Doubling output gain on shoulder/elbow joints only (0–3) with velocity at half strength keeps damping comparable to or better than now (0.86/0.79) while restoring full static torque on the load-carrying joints. Doubling the wrist gains is what breaks stability. Before committing, I want to confirm the plant interpretation, because the case for output gain depends on it: is it really a softer servo (kp, kd both lower) rather than a halved action scale with the original servo? I'll refit the target free-motion data with kp, kd and the action scale all free (delay 2), and do the same on training data as a control. A free-response kd≈10 with scale≈0.05 confirms a softer servo. kd≈14 with scale≈0.025 would mean a halved action scale instead.

```python
def fit_kpkd_s(D,d):
    V,Aa_,DQ,DV=collect(D,d)
    def res(p):
        kp,kd,s=p; dq,dv=step_pred(kp,kd,V,Aa_,scale=s)
        return np.r_[(dq-DQ)/DQ.std(),(dv-DV)/DV.std()]
    r=least_squares(res,[40,12,0.05],bounds=([1,0.1,0.001],[500,100,1]))
    J=r.jac; cov=np.linalg.pinv(J.T@J)*(r.fun**2).mean()
    return r.x.round(4), np.sqrt(np.diag(cov)).round(4), round((r.fun**2).mean(),4)
print('train d0 (kp,kd,scale), se, mse:',fit_kpkd_s(tr,0))
print('target d2:',fit_kpkd_s(tg,2))
# also check with velocities from wider window incl. turn phase (contact) for robustness
def collect2(D,d,t0,t1,joints=(0,1,4,5)):
    Aa=shift(D['actions'][:20],d); O=D['obs'][:20]; out=[[],[],[],[]]
    for j in joints:
        out[0].append(O[:,t0:t1,35+j].ravel()); out[1].append(Aa[:,t0:t1,j].ravel())
        out[2].append((O[:,t0+1:t1+1,14+j]-O[:,t0:t1,14+j]).ravel()); out[3].append((O[:,t0+1:t1+1,35+j]-O[:,t0:t1,35+j]).ravel())
    return [np.concatenate(x) for x in out]
for name,D,d in [('train',tr,0),('target',tg,2)]:
    V,Aa_,DQ,DV=collect2(D,d,300,480)
    def res(p):
        kp,kd,s=p; dq,dv=step_pred(kp,kd,V,Aa_,scale=s); return np.r_[(dq-DQ)/DQ.std(),(dv-DV)/DV.std()]
    r=least_squares(res,[40,12,0.05],bounds=([1,0.1,0.001],[500,100,1])); print(name,'late window (door open, holding)',r.x.round(3),round((r.fun**2).mean(),3))
```