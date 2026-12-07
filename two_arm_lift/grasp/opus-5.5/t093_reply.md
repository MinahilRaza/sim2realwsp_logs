HYPOTHESIS: robot0's gripper in the target environment actuates at about 0.53× the training speed, so the trained arm schedule lifts before robot0's fingers have closed. A constant anticipation offset fixes the average timing but gives a variable time lead, which creates new high closes in some approach patterns.

Before the crash, the run gave a clear picture of best_3's high closes. Nearly all sit on a plateau at about 2.0 cm above the handle: in many approaches the policy pauses there for several steps before its final descent. This happens in hover episodes and also in some not caught by my hover definition (episode 22, yaw +24). A constant offset then closes the fingers during the pause, 15-200 steps ahead of the real training closure. Fast descents also get too much lead: episode 19 passes the plateau at about 5 mm/step and gets a lead of 10 steps where about 7 are needed. The physically correct anticipation is a time lead, i.e. offset proportional to descent speed toward the handle: zero on a plateau, zero in hold, larger in fast final approaches. I will look for h1 units that encode the grip site's vertical velocity in near-handle open-gripper states, and check their values in hold, far reach and lift. Lift is the dangerous case, because an upward-motion reading would push a7 negative while the gripper holds. A unit that tracks descent speed near the handle with low yaw correlation, and sits near its hold value on plateaus, would make a better gate than unit 17.

```python
Xall = obs_tr.reshape(-1,119); H1tr = policy_forward(W_orig, Xall)[4]
ee = np.repeat(np.arange(100),500); tt = np.tile(np.arange(500),100)
vz_all = np.zeros(50000); vz_all[1:] = Xall[1:,56]-Xall[:-1,56]; vz_all[tt==0]=0
gap_all = Xall[:,65]-Xall[:,66]; d0_all = np.linalg.norm(Xall[:,13:16],axis=1); on_all = on[ee]
near = (gap_all>0.06)&(d0_all<0.06)&(tt<np.where(on_all>0,on_all,500))&(tt>3)
far  = (gap_all>0.06)&(d0_all>0.08)&(tt<np.where(on_all>0,on_all,500))&(tt>3)
holdm = Ptr.reshape(-1,6)[:,2]&Ptr.reshape(-1,6)[:,3]&Ptr.reshape(-1,6)[:,5]
liftm = Ptr.reshape(-1,6)[:,2]&(vz_all>0.002)
fast = near&(vz_all<-0.002); plat = near&(np.abs(vz_all)<0.0007)&(Xall[:,15]<-0.012)
yaw_all = yrel[ee]
print('n near', near.sum(), 'fast', fast.sum(), 'plateau', plat.sum(), 'hold', holdm.sum(), 'lift', liftm.sum())
c_v = np.array([cc(H1tr[near,u], -vz_all[near]) for u in range(256)]); c_yw = np.array([cc(H1tr[near,u], yaw_all[near]) for u in range(256)])
c_hz = np.array([cc(H1tr[near,u], Xall[near,15]) for u in range(256)])
od = np.argsort(-np.abs(c_v))
print('unit | corr(descent speed) | corr yaw | corr hz | med fast | med plateau | med hold | med far | med lift(up) | W2[7,u]')
for u in od[:16]:
    print(u, c_v[u].round(2), c_yw[u].round(2), c_hz[u].round(2), *[np.median(H1tr[m,u]).round(2) for m in [fast,plat,holdm,far,liftm]], W_orig['W2'][7,u].round(3))
```