HYPOTHESIS: The 2-step delay plus the 1.2-1.4x stronger arm turn the policy's high-gain velocity and position feedback into a limit cycle of about 7 steps, and accounting for the dead time in the velocity, position and output pathways should remove it.

The variant built from plant constants (alpha_v=phi^2=0.126, 0.042 s lead, pending term through Kq) is the only one whose oscillatory radius is below 1 in every tested state: 0.844 and 0.812, frac>1 0.00. I'm not saving it yet, because my radius has a blind spot. `closed()` only keeps complex modes (angle>0.1), and a median of exactly 0.000 in one row shows it returning an arbitrary eigenvalue when there are none. A real mode above 1, i.e. slow divergence, would have been invisible in every radius I've quoted so far.

The action check also has the wrong reference for a predictor, which should match rho times the intended action at t+2 and not at t. Joint 3 reach error is 0.29 against 0.14 for the original, so under-driving is possible. The gripper's 0.85 late agreement is mostly chatter in the original: the edited sign agrees 0.995 with the 5-step average. In the grasp phase that figure is 0.923, no better than the original's 0.920, and closing starts a median of 1 step later. That's the wrong direction when the gripper itself is 2 steps late.

This run recomputes the full spectrum with real and complex modes separate, varies the plant (delay 1 and 3, gain of either environment), uses the t+2 reference, and checks joint 3 and closing time on target episodes. A real mode above 1 that the original doesn't have, or failure at nearby plants, would reject this candidate.

```python
def spec(o0,P,d):
    phi,beta,c,e=P[:4]; Kq,Kv,Ka=gains(o0); I=np.eye(7)
    K=np.hstack([Kq,Kv+Ka/0.05,-Ka/0.05]); n=21+7*d; M=np.zeros((n,n)); M[:7,:7]=I; M[:7,7:14]=c*I; M[7:14,7:14]=phi*I; M[14:21,7:14]=I
    if d==0: M[:7,:21]+=e*K; M[7:14,:21]+=beta*K
    else:
        M[:7,n-7:]=e*I; M[7:14,n-7:]=beta*I; M[21:28,:21]=K
        for k in range(1,d): M[21+7*k:28+7*k,21+7*(k-1):28+7*(k-1)]=I
    ev=np.linalg.eigvals(M); osc=np.abs(ev.imag)>1e-6; neg=(~osc)&(ev.real<0)
    f=lambda mk: np.abs(ev[mk]).max() if mk.any() else 0.
    return f(osc|neg), f((~osc)&(ev.real>0))     # oscillatory (complex or negative-real) ; positive-real (drift; 1.000 = saturated joint integrator)
def full(tag,N,plants):
    global W
    W=N
    for pn,P,d in plants:
        for nm,SS in (('train',St),('target',S)):
            r=np.array([spec(s,P,d) for s in SS]); print('%-22s %-24s %-6s osc median %.3f p90 %.3f frac>1 %.2f | real median %.3f max %.3f frac>1.001 %.2f'%(tag,pn,nm,np.median(r[:,0]),np.quantile(r[:,0],.9),(r[:,0]>1).mean(),np.median(r[:,1]),r[:,1].max(),(r[:,1]>1.001).mean()))
    W=Wsave
base=[('target plant, delay 2',P_tg,2),('train plant, delay 0',P_tr,0)]
var=[('target plant, delay 1',P_tg,1),('target plant, delay 3',P_tg,3),('train plant, delay 2',P_tr,2)]
full('original',cands['original'],base); full('phys lead+pending',cands['phys, lead + pending'],base+var); full('phys lead, no pending',cands['phys, lead, no pending'],base); full('alpha0.25 comp',cands['alpha0.25 comp (run 9)'],base)
# t+2 reference: edited action at t against rho * intended (5-step averaged) action at t+2, and at t, train episodes
print('\nrms error of edited action vs rho*intended at t and at t+2 (train obs), per phase; joint-3 mean action')
for nm,N in cands.items():
    a=np.clip(policy_forward(N,tro.reshape(-1,60))[5].reshape(100,500,8),-1,1); s=[]
    for lo,hi in ((2,75),(75,110),(110,490)):
        for sh in (0,2):
            r=np.clip(rho*refT[:,lo-2+sh:hi-2+sh,:7],-1,1); s.append(np.sqrt(((a[:,lo:hi,:7]-r)**2).mean()))
    print('%-28s reach t %.3f t+2 %.3f | grasp t %.3f t+2 %.3f | late t %.3f t+2 %.3f | mean a3 reach %.2f (rho*intended %.2f)'%(nm,*s,a[:,2:75,3].mean(),np.clip(rho*refT[:,:73,3],-1,1).mean()))
# gripper closing on recorded TARGET observations: first sustained close, original vs edited, all 20 episodes
ct0=clos_time(tg['actions'][...,7].astype(float)); print('\ntarget: sustained-close step original', ct0)
for nm in ('alpha0.25 comp (run 9)','phys, lead, no pending','phys, lead + pending'):
    a7=np.clip(policy_forward(cands[nm],tgo.reshape(-1,60))[5].reshape(20,500,8)[...,7],-1,1); print('%-26s'%nm, clos_time(a7), '| a7 sign changes t60-160 per ep: orig %.1f edited %.1f'%((np.diff(np.sign(tg['actions'][:,60:160,7]),axis=1)!=0).sum(1).mean(),(np.diff(np.sign(a7[:,60:160]),axis=1)!=0).sum(1).mean()))
open('/work/notes.md','a').write('\n- CORRECTION: radii quoted in runs 8-10 ignored positive-real modes and returned an arbitrary eigenvalue when no complex mode existed (0.000 median). Run 11 recomputes the full spectrum.\n- Run 10: candidate "phys lead+pending" (alpha_v=phi^2, tau_v=c(1+phi), pending via Kq) osc radius 0.844/0.812, frac>1 0; grasp-phase closing 1 step LATER than original (unsolved), joint-3 reach error up 0.14->0.29.\n')
```