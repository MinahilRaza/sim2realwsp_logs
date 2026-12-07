HYPOTHESIS: a 2-step action delay plus a ~1.25x stiffer joint controller makes the policy's high-gain loop unstable (small-signal modes |λ| 1.12–1.36 at period 7–10, mainly joints 2, 4, 5, 6 and 0), and the arm settles into slow limit cycles that spoil the approach, grasp timing and hold.

The unstable modes are carried by joints 2, 0, 4, 5 and 6. Joints 1 and 3, which do the descent and lift, barely participate in reach and pregrasp. The gripper integrates sign(a7) at constant speed, so only the sign matters. On chatter-free hold states a7 is negative in only 0.03% of cases (1st percentile +0.25), so a stabilised arm will keep the hand closed. Smoothing changes mean arm actions by less than 0.03 before the grasp, so removing the chatter should not shift the approach. Before setting strengths I check the other possible differences (cube mass, friction, gripper response) through the residuals of the response model in the hold and the cube slip in the hand. I also look at how the two anticipation variants change actions on steady-motion states, since ρ=0 tells the network that a steadily moving joint is about to stop.

```python
# 1) gripper: target vs train closing response (lag 2)
def grip_open(ob,ac,lag):
    w=ob[:,:,56]-ob[:,:,57]; s=np.sign(ac[:,:,7]); out=[]
    for e in range(ob.shape[0]):
        for t in range(15,490):
            if s[e,t-1]<0 and (s[e,t:t+3]>0).all() and w[e,t+lag]>0.0795 : out.append([w[e,t+lag+k] for k in range(0,10)])
    return np.array(out)
for nm,ob,ac,lag in [('train',tr['obs'],tr['actions'],0),('target',T,At,2)]:
    r=grip_open(ob,ac,lag); print(nm,'closing curve n',len(r),'median',np.median(r,0) if len(r) else None)
# 2) residual of arm response while holding (cube weight signature) & at rest in air
def residual(ob,ac,lag,R,mask):
    v=ob[:,:,31:38]; ts=np.arange(lag,499); P=R['Dv']*v[:,ts]+R['G']*ac[:,ts-lag,:7]; r=v[:,ts+1]-P; m=mask[:,ts]&mask[:,ts+1]
    return r[m].mean(0),r[m].std(0)
w=lambda ob: ob[:,:,56]-ob[:,:,57]
hm=tr['obs'][:,:,2]>0.845; hg=T[:,:,2]>0.845
print('train hold resid',*residual(tr['obs'],tr['actions'],0,RT,hm)); print('target hold resid',*residual(T,At,2,RG,hg))
# 3) slip: cube position in the hand frame, change per step during hold
def slip(ob,mask):
    p,_,_,R=geom(ob[:,:,10:17].reshape(-1,7).astype(float)); rel=R.inv().apply((ob[:,:,0:3].reshape(-1,3)-p)).reshape(ob.shape[0],500,3)
    d=np.diff(rel,axis=1); m=mask[:,1:]&mask[:,:-1]; return d[m].mean(0)*1e3, np.abs(d[m]).mean(0)*1e3, rel[mask].mean(0)*1e3
print('slip mm/step in hand frame train',*slip(tr['obs'],hm)); print('target',*slip(T,hg))
# 4) counterfactual action change of lead variants on smoothed states
def Pmat(tau,gam,chi_v,chi_c,obs_ref,g2c=True):
    """x_hat = x + D x ; per-joint arrays: q+=tau*v ; v=gam*v ; acc=chi_v*v+chi_c*acc; geometry via Jacobian at reference config"""
    P=np.eye(60); q0=obs_ref[:,10:17].mean(0)[None]; 
    r=obs_ref.mean(0)[None].astype(float).copy(); r[:,10:17]=q0
    J=np.zeros((60,7))
    for j in range(7):
        d=np.zeros((1,7)); d[:,j]=1e-4; J[:,j]=((perturb_q(r,d)-perturb_q(r,-d))/2e-4)[0]
    if not g2c: J[7:10]=0
    P[:,31:38]+=J*tau[None,:]
    P[31:38,31:38]=np.diag(gam); P[38:45,31:38]=np.diag(chi_v); P[38:45,38:45]=np.diag(chi_c)
    return P,J
def apply_lead(Wt,P):
    mu=np.asarray(NORM['obs_mean'],float); W2_=dict(Wt); A=Wt['W0'].astype(float)/sdv[None,:]
    W2_['W0']=((A@P)*sdv[None,:]).astype(np.float32); W2_['b0']=(Wt['b0']+A@((P-np.eye(60))@mu)).astype(np.float32); return W2_
ref=trs[:,60:82:5].reshape(-1,60); o1=np.ones(7)
Plist=dict(rho0=Pmat(o1*.0453,o1*.1542,o1*-3.39,o1*0,ref)[0], qlead_only=Pmat(o1*.0453,o1,o1*0,o1,ref)[0], qlead_vcut=Pmat(o1*.0453,o1*.1542,o1*0,o1*0,ref)[0])
# exactness check of the implementation
ck=T[:, 40:60].reshape(-1,60).astype(float); Wl=apply_lead(weights,Plist['rho0']); print('impl check max diff',np.abs(policy_forward(Wl,ck)[5]-policy_forward(weights,ck@Plist['rho0'].T)[5]).max())
for nm,(a0,a1) in dict(early=(5,20),reach=(20,50),pre=(60,85),grasp=(88,100),hold=(150,400)).items():
    so=trs[:,a0:a1:3].reshape(-1,60); base=np.clip(policy_forward(weights,so)[5],-1,1)
    for pn,P in Plist.items():
        x=np.clip(policy_forward(apply_lead(weights,P),so)[5],-1,1); print(nm,pn,'mean change',(x-base).mean(0),'rms',np.sqrt(((x-base)**2).mean(0)))
```