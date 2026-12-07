HYPOTHESIS: The 2-step action latency and the halved servo stiffness change the arm's closed-loop dynamics so that it drifts along its redundant (null-space) directions. At the latch the arm then sits in an unfamiliar configuration (q0, q5 +0.13, q2 −0.1 vs the training twin) where the policy's posture-dependent output stops pushing the lever. The eef–handle geometry itself is almost unchanged.

This sharpens the diagnosis. Against their training twins, 93–99% of the target posture difference lies in the null space of the eef position Jacobian. At handle 1.0 the eef–handle offset of target failures ([0.006, −0.012, 0.011] m) equals that of their successful training twins ([0.007, −0.013, 0.009] m). These placements are already "hard" (eef low) in training. What breaks them in the target is the drifted arm configuration, which the policy reads strongly through joint angles and cos/sin, not the task-space error. The drift already exists at first contact (q0 +0.05) and grows during the turn. Null-space posture is held only by the policy's weak joint-position feedback, so the speed of those slow modes matters. Next I'll compare the slow-mode time constants (the 2nd–6th largest-modulus eigenvalues, excluding period-2–20 fast modes) of the linear model for training, the original target, and candidates F1, F3, F3b. If the target's slow posture modes are much slower than training and an edit restores them, that edit should limit null-space drift.

```python
def slow_tc(eigs, k=(1,6)):
    out=[]
    for ev in eigs:
        ang=np.abs(np.angle(ev)); per=np.where(ang>1e-9,2*np.pi/np.maximum(ang,1e-9),np.inf)
        sl=np.sort(np.abs(ev[per>20]))[::-1]
        sl=sl[sl<0.99999]  # drop exact integrator modes
        tcs=-1/np.log(np.clip(sl[:k[1]-k[0]],1e-6,0.999999))
        out.append(np.pad(tcs,(0,max(0,k[1]-k[0]-len(tcs))),constant_values=np.nan))
    return np.nanmedian(np.array(out),0).round(1)
cfgs3={'TRAIN plant, orig':(50,14.14,0,[1]*7,1.0),'TARGET orig':(25,10,2,[1]*7,1.0),'TARGET F1 vel.5':(25,10,2,[1]*7,0.5),
       'TARGET F3 c2j0-3 vel.5':(25,10,2,[2,2,2,2,1,1,1],0.5),'TARGET F3b c2j0-2 vel.5':(25,10,2,[2,2,2,1,1,1,1],0.5),'TARGET c2 all vel.5':(25,10,2,[2]*7,0.5)}
for name,(kp,kd,d,cv,av) in cfgs3.items():
    e1=closed_loop_eigs3(Kq,Kv,Ka,kp,kd,d,cv,av,av); e2=closed_loop_eigs3(Kq_r,Kv_r,Ka_r,kp,kd,d,cv,av,av)
    print(f'{name:28s} turn slow time-consts (steps)',slow_tc(e1),' reach',slow_tc(e2))
# how many exact-1 modes? (integrators / zero-gain directions)
ev=closed_loop_eigs3(Kq,Kv,Ka,25,10,2,[1]*7,1.0,1.0)
print('n eig >0.9999 per state (median):',np.median([np.sum(np.abs(e)>0.9999) for e in ev]))
```