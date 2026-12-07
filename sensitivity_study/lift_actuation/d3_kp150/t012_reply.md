HYPOTHESIS: A constant 3-step action delay plus a 1.5 times stiffer arm controller (kp about 75) destabilises a policy whose joint feedback is nearly bang-bang, producing a large limit cycle that shakes the arm and flips the gripper command.

Row scaling with k*=10 keeps every sampled oscillatory mode below 1 at the identified target (p90 0.96-0.97) and, with a slow cap of 0.25, even at delay 4-5 or kp 100. The gains at cap 0.35 already exceed 1 in some states at kp 100. The smooth flow keeps its direction (cosine 0.9-0.97) with speed ratios of 0.4-0.8, so no stall on the path, and the smooth hold equilibrium lies only about 4 mm (p10 6-11 mm) lower than the recorded cube height of 0.863, with the gripper command closed in every state (minimum 0.25). Before saving, I check the weakest points: the minimum progress anywhere on the path, the lateral offset at the grasp, the margins at recorded target states, and the gripper's own feedback loop under delay. A stall, a lateral offset above about 1 cm, or a gripper loop with strong feedback would make me change the design.

```python
Sm30=Drow(10,.30); print('row gains',np.round(np.diag(Sm30),3))
# 1) min progress on smooth path, f-40..f
for k_,Sm,vs in (('row 10/.35',Drow(10,.35),.6),('row 10/.30',Sm30,.5),('row 10/.25',Drow(10,.25),.45),('uniform .25',.25*np.eye(7),.45)):
    mn=[];nrm=[]
    for i in range(100):
        su=tr['is_success'][i]
        if not su.any(): continue
        f=int(np.argmax(su)); o=smooth(tr['obs'][i,f-43:f+3].astype(float)); v=o[:,31:38].copy(); x=o.copy(); x[:,38:45]=0; x[:,31:38]=v*vs
        u=np.clip(pre_out(W,x)[:,:7]@Sm.T,-1,1)*.192; r=(u*v).sum(1)/(v*v).sum(1); mn.append(r.min()); nrm.append(np.linalg.norm(u,axis=1).min())
    print(k_,'min progress ratio p0/p5/p50',np.round(np.percentile(mn,[0,5,50]),2),' min |u| rad/s p0/p5/p50',np.round(np.percentile(nrm,[0,5,50]),3))
# 2) offset perpendicular to path before grasp
def perp_offset(Sm,eps=range(100)):
    R=[]
    for i in eps:
        su=tr['is_success'][i]
        if not su.any(): continue
        f=int(np.argmax(su)); o=smooth(tr['obs'][i,f-24:f-8].astype(float)).mean(0); v=o[31:38].copy()
        x=o.copy(); x[38:45]=0; y=pre_out(W,x[None])[0,:7]; u=np.clip(Sm@y,-1,1); al=(u@v)/(v@v)*1.0
        K=jac_dirs(W,x,obs_tangent(x,False),1e-3)[:7]; dl=np.linalg.lstsq(K,np.linalg.solve(Sm,al*v)-y,rcond=5e-2)[0]
        vd=v/np.linalg.norm(v); dl=dl-vd*(vd@dl); Jp,_=jac(x[10:17]); R.append(Jp@dl*1e3)
    return np.round(np.percentile(R,[10,50,90],axis=0),1)
for k_,Sm in (('row 10/.35',Drow(10,.35)),('row 10/.30',Sm30),('row 10/.25',Drow(10,.25))): print(k_,'perp offset mm (rows p10,p50,p90; x y z)',perp_offset(Sm).tolist())
# 3) margins at recorded target states incl. arm-noise variety
for k_,Sm in (('row 10/.35',Drow(10,.35)),('row 10/.30',Sm30),('row 10/.25',Drow(10,.25))):
    print(k_,robust(Sm,20)); r=[]
    for ph in ('approach','near','lifted'):
        for o,g,_ in states(te,ph,40,11):
            K,Kv,Ka=gains(W,o,g,False); r.append(rho_osc(closed(Sm@K,Sm@Kv,Sm@Ka,75,3)))
    print('   target states osc rho med/p90/max',np.round([np.median(r),np.percentile(r,90),max(r)],3))
# 4) gripper loop: da7/d width, da7/d width rate; finger speed per step
w=te['obs'][:,:,56]-te['obs'][:,:,57]; print('finger |dw/dt| max (m/s) train/target', np.abs(np.diff(tr['obs'][:,:,56]-tr['obs'][:,:,57],axis=1)).max()*20, np.abs(np.diff(w,axis=1)).max()*20)
g=[];gv=[]
for o,_,_ in states(tr,'near',40,3):
    D=np.zeros((60,2)); D[56,0]=.5;D[57,0]=-.5; D[58,1]=.5;D[59,1]=-.5; j=jac_dirs(W,o,D,1e-3)[7]; g.append(j[0]);gv.append(j[1])
print('da7/dwidth per m: med',np.median(g),' da7/dwidthrate: med',np.median(gv))
```