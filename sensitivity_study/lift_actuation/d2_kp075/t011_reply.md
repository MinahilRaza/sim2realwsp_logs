HYPOTHESIS: The target's 2-step action delay plus softer arm (kp ≈ 37.5 vs 50) makes the policy's loop gain too high, giving a ~9-step limit cycle. The limit cycle wobbles the approach, triggers the gripper at random heights (first close at z = -42 to -88 mm vs -8 to -25 in training) and opens it in hold.

This confirms the gripper mechanism: in the target the first close command comes at up to 88 mm above the cube and xy errors up to 64 mm, in training at -17 ± 8 mm and 1-19 mm. It also shows a dependence I must respect. The policy has positive velocity feedback in z (near the cube vz is -2.05 with the recorded velocity and -0.69 at zero velocity), so a plain arm scaling would weaken the descent. If motion is slowed by s, the policy should read qd/s to make the same decision. So I compare three forms: uniform g, g with smaller rows for the saturated joints 1 and 3 (path-preserving), and either one combined with vel columns scaled by 1/s. For each I report the spectral radius in the target and training loops. I also report how the steady eef velocity direction and lateral/descent balance compare with training at matched approach states, where the edited policy should keep the training direction (cos ≈ 1). The best candidate keeps direction and gives rho ≤ 1 everywhere.

```python
def rows(W,gv):
    W={k:v.copy() for k,v in W.items()}; gv=np.asarray(gv,float); W['W2'][:7]*=gv[:,None]; W['b2'][:7]*=gv; return W
def eefv(W,X,gain):
    a=np.clip(policy_forward(W,X)[5][:,:7],-1,1); return gain*np.array([(Jac(q)@ai)[:3] for q,ai in zip(X[:,10:17],a)])*1e3/20
def cmp_path(Wc,s,X):
    v0=eefv(Wo,X,.161); Y=set_vel(X,s); v1=eefv(Wc,Y,.141)
    n0=np.linalg.norm(v0,axis=1); n1=np.linalg.norm(v1,axis=1); cos=(v0*v1).sum(1)/np.maximum(n0*n1,1e-6)
    return np.median(cos),np.percentile(cos,10),np.median(n1/np.maximum(n0,1e-6)),np.median(np.abs(v1[:,2])/np.maximum(np.abs(v0[:,2]),.05)),np.median(np.abs(v1[:,1]/np.maximum(np.abs(v0[:,1]),.05)))
def scan2(Wc): 
    return ' | '.join('%s tgt med %.3f p90 %.3f trn p90 %.3f'%(nm,*scan(Wc,S_,held,37.5,2)[:2],scan(Wc,S_,held,50,0)[1]) for nm,S_,held in [('ap',ap,False),('gr',gr,False),('ho',ho,True)])
g1=lambda g,g1v,g3v: [g,g1v,g,g3v,g,g,g]
C={}
for g in (.5,.45,.4,.35):
    C['u%.2f'%g]=rows(Wo,[g]*7)
C['p.5/.3/.4']=rows(Wo,g1(.5,.3,.4)); C['p.5/.25/.35']=rows(Wo,g1(.5,.25,.35)); C['p.4/.25/.3']=rows(Wo,g1(.4,.25,.3))
for nm,gv in [('u.45',[.45]*7),('p.5/.3/.4',g1(.5,.3,.4))]:
    for sv in (1.5,2.):
        C['%s velx%.1f'%(nm,sv)]=rows(edit_W(Wo,vel=sv),gv); C['%s velx%.1f acc0'%(nm,sv)]=rows(edit_W(Wo,vel=sv,acc=0),gv)
for c,Wc in C.items():
    print('%-18s'%c,scan2(Wc))
    print('     path: s=.5  cos med %.3f p10 %.3f  |v| ratio %.2f  |vz| ratio %.2f |vy| ratio %.2f'%cmp_path(Wc,.5,ap), '| grasp: cos med %.3f p10 %.3f |v| %.2f vz %.2f vy %.2f'%cmp_path(Wc,.5,gr))
```