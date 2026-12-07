HYPOTHESIS: a 2-step action delay plus a ~1.25x stiffer joint controller makes the policy's high-gain loop unstable (small-signal modes |λ| 1.12–1.36 at period 7–10), and the arm settles into slow limit cycles that spoil the approach, grasp timing and hold.

The table ranks the alternatives clearly. Undoing only the actuator ratio (0.85) is not enough (pregrasp 1.159, hold 1.292), and lead alone makes it worse (1.343). Gain 0.5 alone leaves the hold unstable (1.086). Lead + cut + gain 0.4/0.6 is stable in all phases at delays 0–3 (hold 0.936, all states below 1.03). Gain and velocity-cut edits do not move the equilibria of the policy, but removing the chatter could, since in training the chatter averages a nonlinear function. So I now compute, from the original network on the recorded states with v=acc=0, where the policy's own resting point lies. In the hold this is the z height where the arm action vanishes (Newton on a(q)=0 with exact geometry). At the grasp I check whether the still policy commands a lift. I also check the raw outputs of joints 1 and 3 during the approach, to see whether scaling them changes the descent path.

```python
def still(o): 
    o=o.astype(float).copy(); o[:,31:45]=0; o[:,58:60]=0; return o
def raw(Wt,o): return policy_forward(Wt,o)[5]
# raw j1, j3 out along the approach
for nm,ob in [('train',trs),('target',tas)]:
    r=raw(weights,ob.reshape(-1,60)).reshape(ob.shape[0],500,8)
    for t in (0,5,10,20,30,40,50,60,70,76,80,84,88,92,96,100,105): print(nm,t,'raw j1 %.2f j3 %.2f (p10 %.2f %.2f) a7 %.2f'%(np.median(r[:,t,1]),np.median(r[:,t,3]),np.percentile(r[:,t,1],10),np.percentile(r[:,t,3],10),np.median(r[:,t,7])),'z eef-cube %.3f xy %.3f'%(np.median(-ob[:,t,9]),np.median(np.linalg.norm(ob[:,t,7:9],axis=1))))
# cartesian command of the still policy at recorded states: v_z ~ J_z a
def Jac_p(q):
    J=np.zeros((len(q),3,7))
    for j in range(7):
        d=np.zeros((1,7)); d[0,j]=1e-4; J[:,:,j]=(geom(q+d)[0]-geom(q-d)[0])/2e-4
    return J
Jz=lambda o: Jac_p(o[:,10:17].astype(float))
for nm,(a0,a1) in dict(pre=(70,85),grasp=(90,98),lift=(98,110),hold=(120,400)).items():
    so=trs[:,a0:a1:2].reshape(-1,60); a_rec=np.clip(raw(weights,so),-1,1); a_s=np.clip(raw(weights,still(so)),-1,1); J=Jz(so)
    print(nm,'cart cmd (mm/step at 8.7e-3 rad/step) smoothed',(np.einsum('nij,nj->ni',J,a_rec[:,:7])*8.7).mean(0),'still',(np.einsum('nij,nj->ni',J,a_s[:,:7])*8.7).mean(0),'a7 still pcts',np.percentile(raw(weights,still(so))[:,7],[1,10,50]))
# equilibrium of the original policy in hold (damped Newton on a(q)=0, cube held)
def equil(Wt,o,iters=60,step=.5,held=True):
    o=still(o).copy(); n=len(o)
    for it in range(iters):
        K=np.zeros((n,7,7)); a=raw(Wt,o)[:,:7]
        for j in range(7):
            d=np.zeros((n,7)); d[:,j]=2e-3; K[:,:,j]=(raw(Wt,perturb_q(o,d,held))-raw(Wt,perturb_q(o,-d,held)))[:,:7]/4e-3
        dq=np.array([-np.linalg.lstsq(K[i],a[i],rcond=.05)[0] for i in range(n)]); m=np.abs(dq).max(1,keepdims=True); dq*=np.minimum(1,.02/np.maximum(m,1e-9))*step
        o=perturb_q(o,dq,held)
    return o,np.abs(a).max(1)
sel_=[e for e in range(100) if tr['success'][e]][:24]; h0=trs[sel_,200]; h0=h0[h0[:,2]>.845]
oe,res=equil(weights,h0); print('equilibrium: residual |a| median',np.median(res),'max',res.max(),' z cube at eq pcts 0/10/50/90/100',np.percentile(oe[:,2],[0,10,50,90,100]),'recorded z',np.percentile(h0[:,2],[0,50,100]),' dq moved',np.abs(oe[:,10:17]-h0[:,10:17]).max(1).mean(), 'a7 at eq',np.percentile(raw(weights,oe)[:,7],[0,10,50]))
```