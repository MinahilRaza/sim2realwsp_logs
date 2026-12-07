HYPOTHESIS: The target carton is about 3.7 cm shorter (centre 1.84 cm lower, top 3.7 cm lower). The policy's dip-and-close grasp depth is set by absolute arm height, so its first closure lands on or above the short carton's top, and recovery through slow retries often fails.

The edit builder works. The edited network on raw observations matches the original network on the constant-offset-transformed observations (max |Δa| 0.0008; the residual comes from clipped joint_acc inputs). It approximates the ideal per-state virtual remapping well: mean |Δa| 0.027-0.033 from the exact virtual-state actions, against 0.09-0.11 for the unedited network. A static identity cannot show the closed-loop effect, though. Does the first dip now end about 3.7 cm lower, and when does the gripper close? To predict that offline I'll build a kinematic model of the pre-contact approach, fitted on recorded data (joint response, joint_vel/acc definitions, gripper finger response, eef_quat_site relation). It will be validated by reproducing recorded first-closure heights for both training and target before I use it on the edit. First I need the relations between the derived observation fields.

```python
o=tr['obs'][3]; a=tr['actions'][3]
# eef_quat_site relation
rel=[(Rot.from_quat(o[t,52:56]).inv()*Rot.from_quat(o[t,56:60])).as_rotvec() for t in range(0,500,50)]
print('quat_site rel rotvec', np.round(rel,3))
dq=np.diff(o[:,14:21],axis=0)
jv=o[1:,35:42]
for j in range(7):
    X=np.c_[dq[1:,j]/0.05, dq[:-1,j]/0.05]; c=np.linalg.lstsq(X,jv[1:,j],rcond=None)[0]; r=jv[1:,j]-X@c
    print('jv',j,np.round(c,3),'R2 %.3f'%(1-r.var()/jv[1:,j].var()), end=' | ')
    ja=o[2:,42+j]; X2=np.c_[(jv[1:,j]-jv[:-1,j])/0.05]; c2=np.linalg.lstsq(X2,ja,rcond=None)[0]; r2=ja-X2@c2
    print('ja',np.round(c2,3),'R2 %.3f'%(1-r2.var()/ja.var()))
g=o[:,60]-o[:,61]
for t in range(0,120,6): print(t, 'grip_a %+.2f'%a[t,7], 'q %.4f'%g[t], 'qpos',np.round(o[t,60:62],4),'qvel',np.round(o[t,62:64],4))
```