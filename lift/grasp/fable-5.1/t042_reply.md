HYPOTHESIS: The policy never learned to align the wrist yaw with the cube (relative yaw at closing is uniform in training) because soft training contacts made grasp geometry irrelevant; in the target's rigid contacts, diagonal (|relyaw|>35°) and off-centre grasps pop out or wedge, which accounts for 5 of the 7 problem episodes.

The last run showed a clean geometric separation: in the target all 7 episodes with |relyaw|≥35° at closing had trouble (2 pop-outs, 2 wedges, 1 frozen deadlock; only ep3/ep10 with offsets ≤4 mm held), whereas 12 of 13 better-aligned grasps succeeded cleanly (ep6, the asymmetric hold, being the exception), and even in training 7 of 9 failures were diagonal grasps. The training relyaw histogram is flat (17/8/17/22/20/16), so there is no learned alignment pathway to amplify; an alignment behaviour would have to be added. Before designing one, I need to know whether the rest of the network tolerates a rotated wrist: I will counterfactually rotate joint 7 by ±20–40° (updating joint_pos/cos/sin and both eef quaternions consistently) on approach observations and measure how much the other actions change; I also check the eef-yaw/q7 sign relation and the spread of q7 and eef yaw at grasp. If the arm/gripper actions stay nearly unchanged under wrist rotation, a wrist-alignment term on a[6] is feasible; if they change a lot, I must also blind the network to the wrist-angle inputs or choose a different fix.

```python
def quat_to_R(q):
    x,y,z,w=q[...,0],q[...,1],q[...,2],q[...,3]
    R=np.empty(q.shape[:-1]+(3,3))
    R[...,0,0]=1-2*(y*y+z*z); R[...,0,1]=2*(x*y-z*w); R[...,0,2]=2*(x*z+y*w)
    R[...,1,0]=2*(x*y+z*w); R[...,1,1]=1-2*(x*x+z*z); R[...,1,2]=2*(y*z-x*w)
    R[...,2,0]=2*(x*z-y*w); R[...,2,1]=2*(y*z+x*w); R[...,2,2]=1-2*(x*x+y*y)
    return R
def quat_mul(a,b): # (x,y,z,w) Hamilton a*b
    ax,ay,az,aw=a[...,0],a[...,1],a[...,2],a[...,3]; bx,by,bz,bw=b[...,0],b[...,1],b[...,2],b[...,3]
    return np.stack([aw*bx+ax*bw+ay*bz-az*by, aw*by-ax*bz+ay*bw+az*bx, aw*bz+ax*by-ay*bx+az*bw, aw*bw-ax*bx-ay*by-az*bz],-1)
def eef_xangle(q):
    R=quat_to_R(q); return np.arctan2(R[...,1,0],R[...,0,0])
# cube quat stats
cq=otr[:,0,3:7]; print("cube quat w range",cq[:,3].min(),cq[:,3].max(),"|x|,|y| max",np.abs(cq[:,:2]).max())
# eef at grasp (t=85) in train
t0=85; q7=otr[:,t0,16]; psi=eef_xangle(otr[:,t0,48:52]); psi_s=eef_xangle(otr[:,t0,52:56])
print("q7 at t85: mean %.3f std %.3f; eef xangle mean %.3f std %.3f ; site xangle mean %.3f std %.3f"%(q7.mean(),q7.std(),psi.mean(),psi.std(),psi_s.mean(),psi_s.std()))
print("q7 range over all train steps", otr[:,:,16].min(), otr[:,:,16].max(), " cols 16 norm mean/std", NORM['obs_mean'][16], np.sqrt(NORM['obs_var'][16]))
# relation dq7 vs dpsi within episodes (t 10..90)
dq=np.diff(otr[:,10:90,16],axis=1).ravel(); dpsi=np.diff(np.unwrap(eef_xangle(otr[:,10:90,48:52]),axis=1),axis=1).ravel()
print("slope dpsi/dq7:", np.polyfit(dq,dpsi,1)[0], "corr", np.corrcoef(dq,dpsi)[0,1])
# recheck relyaw with x-axis angle (fold 90) at close for target problem eps
for e in [0,8,15,16,18,3,10,6]:
    t=grasp_stats(otg,atg,e)['t_close']; th=yaw(otg[e,t,3:7]); ps=eef_xangle(otg[e,t,48:52])
    print(e,"relyaw(xaxis) %.1f"%fold90(th-ps), " old %.1f"%fold90(th-yaw(otg[e,t,48:52])))
# counterfactual wrist rotation on train approach observations
def rotate_wrist(obs, delta):  # delta rad added to q7; eef quats rotated about world z by s*delta
    o=obs.copy(); o[...,16]+=delta; o[...,23]=np.cos(o[...,16]); o[...,30]=np.sin(o[...,16])
    s_sign = np.sign(np.polyfit(dq,dpsi,1)[0])
    r=np.zeros(obs.shape[:-1]+(4,)); r[...,2]=np.sin(s_sign*delta/2); r[...,3]=np.cos(s_sign*delta/2)
    o[...,48:52]=quat_mul(r,obs[...,48:52]); o[...,52:56]=quat_mul(r,obs[...,52:56])
    return o
for tt in [30,60,80]:
    ob=otr[:,tt]; a0=policy_act(W,ob)
    for dd in [-40,-20,20,40]:
        a1=policy_act(W,rotate_wrist(ob,np.radians(dd)))
        print("t=%d delta=%+d: mean|da| arm %.3f  da6 %.3f  da7 %.3f  sign-flip frac a7 %.2f"%(tt,dd,np.abs(a1[:,:6]-a0[:,:6]).mean(),(a1[:,6]-a0[:,6]).mean(),(a1[:,7]-a0[:,7]).mean(),(np.sign(a1[:,7])!=np.sign(a0[:,7])).mean()))
```