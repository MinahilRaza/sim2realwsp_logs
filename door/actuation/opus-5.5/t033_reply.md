HYPOTHESIS: The 2-step action latency and the softer servo (kp 50→25, kd 14→10) make the policy's joint-velocity/acceleration feedback too strong for the target, causing lightly damped oscillation and slower posture correction, null-space drift, and a stall at the latch. Reading joint motion at ~half strength restores the training closed-loop dynamics, but it also shifts the gripper command because the gripper reads the same inputs.

The gripper's velocity dependence comes mainly from joint 0's velocity (−0.23 per std, and v0 is ~2 std during the turn) and from acc of joints 0–2 (+0.14–0.18 per std). Halving those shifts the turn-phase gripper command toward closing. For the arm dynamics, joints 2–6 matter most; joint 1 barely matters because it is mostly saturated. To judge whether the gripper side effect is material, I'll model the gripper as the sign-integrator I remember from robosuite's Panda gripper: the command moves ~0.25 per policy step toward ±1. I'll treat that as an assumption and validate it against the recorded finger widths in training. Then I'll predict, on training trajectories (a proxy for the F1 target trajectories, given the dynamics match), the handle angle at which the fingers would start closing under the original policy vs F1 variants. Closing still after contact and during the turn would mean the side effect is benign timing; closing during the approach would be a problem.

```python
def grip_integrate(a7, step=0.25, c0=-1.0, delay=0):
    c=np.full(a7.shape[0],c0); out=np.zeros_like(a7)
    a=np.zeros_like(a7); 
    if delay: a[:,delay:]=a7[:,:-delay]
    else: a=a7
    for t in range(a7.shape[1]):
        c=np.clip(c+step*np.sign(a[:,t]),-1,1); out[:,t]=c
    return out
# validate on training: compare integrator state with observed finger width w (open 0.08 ~ c=-1)
Wd=tr['obs'][:,:,60]-tr['obs'][:,:,61]
for st in [0.1,0.25,0.5]:
    C=grip_integrate(tr['actions'][:,:,7],st)
    pred_w=np.clip(0.04*(1-C),0,0.08)  # free-finger width
    # compare in free phase (reach, before contact): next-step width
    mfree=phase_mask(tr['obs'])['reach'][:,1:]
    print('step',st,'corr free-phase',np.corrcoef(pred_w[:,:-1][mfree],Wd[:,1:][mfree])[0,1].round(3),' MAE',np.abs(pred_w[:,:-1][mfree]-Wd[:,1:][mfree]).mean().round(4))
def close_hq(W_,D,eps,step=0.25,delay=0,thr=0.0):
    O=D['obs'][eps]; X=O.reshape(-1,64); a7=np.clip(policy_forward(W_,X)[5][:,7],-1,1).reshape(O.shape[0],-1)
    C=grip_integrate(a7,step,delay=delay); res=[]
    for i in range(len(eps)):
        idx=np.where(C[i]>thr)[0]; res.append(abs(O[i,idx[0],13]) if len(idx) else np.nan)
    return np.array(res)
WF1b=make_input_scale(Worig,vel,0.5)
WF1c=make_input_scale(Worig,vel[1:],0.5)
for nm,W_ in [('orig',Worig),('F1 vel+acc',WF1),('F1b vel only',WF1b),('F1c vel j1-6',WF1c)]:
    h=close_hq(W_,tr,okeps[:60]); g=grip_check(Worig,W_,tr,okeps)
    print(f'{nm:14s} hq when integrator crosses 0 (median, 10th pct): {np.nanmedian(h):.2f} {np.nanpercentile(h,10):.2f}  frac before contact(hq<0.05): {np.mean(h<0.05):.2f} | turn mean a7 {g["turn"][2]}, sign agr {g["turn"][0]}')
```