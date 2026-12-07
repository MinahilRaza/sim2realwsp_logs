HYPOTHESIS: a 2-step action delay plus a ~1.25x stiffer joint controller makes the policy's high-gain loop unstable (small-signal modes |λ| 1.12–1.36 at period 7–10), and the arm settles into slow limit cycles that spoil the approach, grasp timing and hold.

Gripper speed and arm residuals while holding are identical in both environments (means within 0.0005 rad/s), so neither the gripper speed nor the cube mass has changed. Cube slip in the hand is larger in the target, 0.040 vs 0.007 mm/step in z, which could be the wobble and hand opening or a lower friction; I will test it on steps where the hand has been commanded closed for a long time. The counterfactual shows an important trap: cutting the velocity of all joints changes the pregrasp action by up to +0.68 (joint 5) and +0.44 (joint 0). Those inputs carry the steady velocities of joints 1 and 3, so the velocity cut must be limited to the wobbling joints. Position lead alone barely changes smooth behaviour (below 0.04), as a pure anticipation should. Next: the per-joint version, and the gains seen by each joint.

```python
def slipcond(ob,ac,lag,thr=0.845,n=8):
    p,_,_,R=geom(ob[:,:,10:17].reshape(-1,7).astype(float)); rel=R.inv().apply((ob[:,:,0:3].reshape(-1,3)-p)).reshape(ob.shape[0],500,3)
    cl=np.zeros(ob.shape[:2],bool); 
    for t in range(n+lag,500): cl[:,t]=(ac[:,t-lag-n:t-lag,7]>0).all(1)
    vh=np.abs(ob[:,:,31:38]).max(2)
    m=(ob[:,:,2]>thr)&cl; d=np.full(ob.shape[:2],np.nan); d[:,1:]=(rel[:,1:]-rel[:,:-1])[:,:,2]*1e3; mm=m&np.roll(m,1,1)
    return d[mm],mm.sum(),rel
for nm,ob,ac,lag in [('train',tr['obs'],tr['actions'],0),('target',T,At,2)]:
    d,n,rel=slipcond(ob,ac,lag); print(nm,'closed>=8 steps: n',n,'z slip mean',d.mean().round(5),'abs',np.abs(d).mean().round(4),'pcts',np.percentile(d,[5,50,95]))
# not-all closed windows
    z=np.full(ob.shape[:2],np.nan); z[:,1:]=(rel[:,1:]-rel[:,:-1])[:,:,2]*1e3
    op=np.zeros(ob.shape[:2],bool)
    for t in range(6+lag,500): op[:,t]=(ac[:,t-lag-3:t-lag,7]<0).sum(1)>=2
    m=(ob[:,:,2]>.845)&op; print('   recent opening (>=2 of 3): n',m.sum(),'z slip mean',np.nanmean(z[m]) if m.any() else None)
v=trs[:,:,31:38]
for nm,(a0,a1) in dict(early=(5,20),reach=(20,50),pre=(60,85),grasp=(88,100),hold=(150,400)).items():
    print(nm,'mean v',v[:,a0:a1].mean((0,1)),'std',v[:,a0:a1].std((0,1)))
wob=np.array([1,0,1,0,1,1,1.]); st=1-wob
Plist={'lead':Pmat(o1*.0453,o1,o1*0,o1,ref)[0],
 'lead+cut_wob':Pmat(o1*.0453,st+wob*.1542,o1*0,st,ref)[0],
 'lead+half_wob':Pmat(o1*.0453,st+wob*.5,o1*0,st+.5*wob,ref)[0]}
for nm,(a0,a1) in dict(early=(5,20),reach=(20,50),pre=(60,85),grasp=(88,100),hold=(150,400)).items():
    so=trs[:,a0:a1:3].reshape(-1,60); base=np.clip(policy_forward(weights,so)[5],-1,1)
    for pn,P in Plist.items():
        x=np.clip(policy_forward(apply_lead(weights,P),so)[5],-1,1); print(nm,pn,'mean',(x-base).mean(0),'rms',np.sqrt(((x-base)**2).mean(0)))
```