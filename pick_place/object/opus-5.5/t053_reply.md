HYPOTHESIS: The carton is about 3.6 cm shorter. The policy's gripper closes through a self-reinforcing loop driven by gripper_qvel, gripper_qpos and joint velocity/acceleration feedback, not by the carton's height. The close therefore commits at about the training approach state, while the fingers are still at or above the shorter carton's top, and they close on air. Episodes succeed only when the command keeps dithering long enough for the hand to descend about 3–4 cm further.

The swap attribution shows the rise in gripper pre-activation before closing is explained by gripper_qvel (−1.1 to −2.4 when its earlier value is restored), gripper_qpos (+0.5 to +1.1) and joint_vel/joint_acc (±1). The carton-related inputs contribute under 0.2. So the close is a dynamical feedback decision; what matters is the hand height at the moment the closing commits. Next I will (a) check from data that the gripper behaves like a sign integrator, with the finger target moving by a fixed step per policy step in the direction of sign(a7) (as I recall robosuite's Panda gripper does; treated as an assumption to verify). (b) I will characterise the close-onset state (eef_z, rz, horizontal distance, hand speed) in training and target. I want to know whether onset happens at a fixed absolute height or at a fixed state relative to the carton. Onset at the same absolute eef_z in both environments, and finger motion matching the cumulative sign of the commands, would confirm the picture.

```python
# (a) sign-integrator check in free space (no contact): fingers before grasp, early steps
X=[];Y=[]
for i in range(100):
    g=tr['phase_first_step'][i,1]; g=g if g>0 else 200
    for t in range(1,min(g-2,200)):
        X.append([np.sign(Oa[i,t,7]),Oa[i,t,7],Oo[i,t,60]]); Y.append(Oo[i,t+1,60]-Oo[i,t,60])
X=np.array(X);Y=np.array(Y)
for sg in [-1,1]:
    m=X[:,0]==sg
    # split by magnitude
    for lo,hi in [(0,0.3),(0.3,0.7),(0.7,1.01)]:
        mm=m&(np.abs(X[:,1])>=lo)&(np.abs(X[:,1])<hi)&(X[:,2]>0.01)&(X[:,2]<0.039)
        print(f'sign {sg:+d} |a| in [{lo},{hi}) n {mm.sum():5d} mean d_fq {Y[mm].mean()*1000:+.3f} mm  std {Y[mm].std()*1000:.3f}')
# (b) close onset: first step after t20 where fq < 0.036 and stays decreasing
def onset(D):
    O=D['obs']; rows=[]
    for i in range(O.shape[0]):
        fq=O[i,:,60]; idx=np.where((fq[20:]<0.035))[0]
        if len(idx)==0: rows.append([np.nan]*6); continue
        t=idx[0]+20; o=O[i,t]
        sp=np.linalg.norm(O[i,t,49:52]-O[i,t-1,49:52])*1000
        rows.append([t,o[51],o[51]-o[9],np.linalg.norm(o[49:51]-o[7:9]),sp, D['success'][i]])
    return np.array(rows)
on_tr=onset(tr); on_tg=onset(tg)
cols=['t','eef_z','rz','dxy','speed_mm','succ']
print('TRAIN onset median',dict(zip(cols,np.nanmedian(on_tr,0).round(4))),'\n p10',np.nanpercentile(on_tr,10,0).round(4),'\n p90',np.nanpercentile(on_tr,90,0).round(4))
print('TARGET onset per episode\n',pd.DataFrame(np.c_[seeds_tg,on_tg],columns=['seed']+cols).round(3).to_string())
```