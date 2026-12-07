HYPOTHESIS: The target arm responds 2 steps late and about 0.7× as fast. Under that delay the policy's arm feedback loop becomes a 1.5 Hz limit cycle, and the large low-frequency swings in joint velocity pass into the gripper output and trigger closing too early. The early close produces high, weak grasps.

Run 47 shows that at matched gripper-to-cube geometry, target and training states give nearly the same mean a7 pre-activation (−0.228 vs −0.218). So no systematic input misreading causes the early close. What stands out is the spread: swapping joint_vel changes a7 by ±0.36 (sd) and gripper_qvel by ±0.22, an order of magnitude more than any position group. In training these velocity fluctuations alternate at about 10 Hz and average out. In target they come as roughly 0.7 s swings, which easily produce 5+ consecutive "close" commands before the gripper is low enough. The root cause to fix is therefore the instability of the arm loop under delay. To design a principled fix I am building a linearised closed-loop model from data. This run collects the measurement relations: joint_acc vs joint_vel, Δq vs v, and a kinematic Jacobian mapping Δq to the eef, quaternion, gripper-to-cube and cube features. High R² (>0.95) will let me compose them with the policy's input Jacobian; poor fits mean I need state-dependent Jacobians.

```python
# 1) measurement relations
def fit(X,Y):
    c,*_=np.linalg.lstsq(X,Y,rcond=None); r2=1-((Y-X@c)**2).sum(0)/((Y-Y.mean(0))**2).sum(0); return c,r2
V=[];A=[];Q=[]
for D,idx in [(tr,range(100))]:
    for e in idx:
        o=D['obs'][e]; V.append(o[:,F['joint_vel']]); A.append(o[:,F['joint_acc']]); Q.append(o[:,F['joint_pos']])
X1=[];Y1=[];X2=[];Y2=[]
for v,a,q in zip(V,A,Q):
    for j in range(7):
        X1.append(np.c_[v[1:,j],v[:-1,j]]); Y1.append(a[1:,j])
        X2.append(np.c_[v[1:,j],v[:-1,j]]); Y2.append(q[1:,j]-q[:-1,j])
c1,r1=fit(np.vstack(X1),np.concatenate(Y1)); c2,r2_=fit(np.vstack(X2),np.concatenate(Y2))
print("acc[t] = %.3f v[t] + %.3f v[t-1]  R2 %.3f"%(c1[0],c1[1],r1))
print("q[t]-q[t-1] = %.4f v[t] + %.4f v[t-1]  R2 %.4f"%(c2[0],c2[1],r2_))
# 2) kinematic Jacobian of features wrt q, using step differences, in near-cube phase (t>=60), separately pre-grasp & hold
feat=['eef_pos','eef_quat','eef_quat_site','gripper_to_cube_pos','cube_pos','cube_quat']
def kin_jac(D, idxs, phase):
    dQ=[];dF=[]
    for e in idxs:
        o=D['obs'][e]; z=o[:,F['cube_pos']][:,2]
        tl=int(np.argmax(z>0.84)) if (z>0.84).any() else 500
        ts=np.arange(40,tl-15) if phase=='pre' else np.arange(tl+20,499)
        if len(ts)<5: continue
        dQ.append(o[ts+1][:,F['joint_pos']]-o[ts][:,F['joint_pos']])
        dF.append(np.hstack([o[ts+1][:,F[f]]-o[ts][:,F[f]] for f in feat]))
    dQ=np.vstack(dQ);dF=np.vstack(dF)
    J,r2=fit(dQ,dF)
    return J.T, r2   # J: (nfeat,7)
for ph in ['pre','hold']:
    J,r2=kin_jac(tr,range(100),ph)
    names=[f"{f}[{i}]" for f in feat for i in range(F[f].stop-F[f].start)]
    print(ph, " R2:", {n:round(float(x),3) for n,x in zip(names,r2)})
Jpre,_=kin_jac(tr,range(100),'pre'); Jhold,_=kin_jac(tr,range(100),'hold')
```