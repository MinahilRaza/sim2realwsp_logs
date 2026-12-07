HYPOTHESIS: The target delays every action by 3 steps (150 ms) and halves the joint controller stiffness (kp about 25 instead of 50, still critically damped). The loop gain of the lateral/wrist joints (j0, j2, j4, j6) is too high for that delay, so they enter a limit cycle (period 13–16 steps) that ruins alignment and gripper timing, while the sagittal joints stay stable.

The critical scale for the lateral block in the target is 0.5–0.95 (below 1 means unstable), compared with about 1 in training, and the sagittal block's is 1.35–3 (stable). Scaling the lateral rows to 0.25–0.35 brings the full 7-joint oscillatory ρ to 0.91–0.96. The gripper output a7 depends strongly on lateral joint angle (−15 to −19 per rad), so a ±20 mm sway flips its sign. That explains the premature closing and opening. Before choosing an edit I want to rule out other target changes in payload or gripper mechanics. I will also check what a7 does once the fast chatter is gone, by evaluating the policy on chatter-averaged training states. I expect equal payload residuals and equal finger speeds in both environments, and a7 clearly positive when held and negative in approach.

```python
# payload disturbance
def resid(D,k,mod,lift):
    out=[]
    for e in range(len(D['success'])):
        o=D['obs'][e];a=D['actions'][e]; held=(o[:,2]>0.845)
        for t in range(12,498):
            if (held[t-6:t+2].all() if lift else (t<70)):
                v=o[t,31:38];out.append(o[t+1,31:38]-mod['a']*v-mod['b']*a[t-k,:7])
    return np.array(out)
for nm,D,k,mod in [('train',tr,0,mod_tr),('target',tg,3,mod_tg)]:
    r=resid(D,k,mod,True); f=resid(D,k,mod,False); print(nm,'held resid accel-equivalent (rad/s^2)',((r.mean(0)-f.mean(0))/mod['b']*(2.5 if k==0 else 1.25)),'n',len(r))
# gripper: free opening/closing speeds by delayed sign
for nm,D,k in [('train',tr,0),('target',tg,3)]:
    op=[];cl=[]
    for e in range(len(D['success'])):
        o=D['obs'][e];a=D['actions'][e,:,7]; w=o[:,56]
        for t in range(12,499):
            s=np.sign(a[t-k-7:t-k+1])
            if t-k-7>=0 and (s>0).all(): cl.append((w[t],w[t+1]-w[t]))
            if t-k-7>=0 and (s<0).all(): op.append((w[t],w[t+1]-w[t]))
    cl=np.array(cl);op=np.array(op)
    print(nm,'closing dw p5',np.percentile(cl[:,1],5) if len(cl) else None,'opening dw p95',np.percentile(op[:,1],95))
    print('  first steps width', D['obs'][:5 if nm=='train' else 5,0:12,56].mean(0))
# slip rate while held and closing
for nm,D in [('train',tr),('target',tg)]:
    s=[]
    for e in range(len(D['success'])):
        o=D['obs'][e]; h=o[:,2]>0.845
        for t in range(100,495):
            if h[t:t+5].all(): s.append(np.linalg.norm(o[t+4,7:10]-o[t,7:10])/4)
    print(nm,'slip mm/step med/p90',1000*np.percentile(s,[50,90]))
# chatter-averaged states
def avg_obs(o,t,n=8): return o[t-n//2:t+n//2].mean(0)
for lab,ts in [('approach t60',[60]),('t70',[70]),('t80',[80]),('held t150',[150]),('held t250',[250]),('held t400',[400])]:
    A=np.array([avg_obs(tr['obs'][e].astype(float),t) for e in range(100) if tr['success'][e] for t in ts]); u=out_raw(W,A)
    M=np.array([tr['actions'][e,t-4:t+4].mean(0) for e in range(100) if tr['success'][e] for t in ts])
    print(lab,'mean action',M.mean(0),'| raw at mean state',u.mean(0),'a7 frac>0',(u[:,7]>0).mean())
```