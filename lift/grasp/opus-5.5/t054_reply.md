HYPOTHESIS: The target cube is about 3x heavier, and grip force is already saturated. Grasps on a cube yawed 30-45° relative to the fingers therefore slip out under the extra weight. The policy never aligns its wrist with the cube yaw, so such diagonal grasps (and failed re-grasps at the same yaw) cause the target losses. Payload sag is only a minor margin effect.

Closing the fingers rotates diagonal cubes only slightly toward alignment, and similarly in both environments (|rel| 35.9° → 33.8° in train, 35.4° → 32.1° in target). So the heavier cube does not worsen grasp geometry. The same diagonal grasp simply fails under the heavier load: training ep0 holds a -44.8° grasp to the end, while target ep0 drops it twice. The cause-level remedy would be to make the policy align the wrist (joint 7) with the cube's faces before closing. That is a new behaviour that changes joint 7 by up to 45°, far outside what the policy saw in training (dj7 0-5°). Before considering it, I must know how the rest of the network reacts when the wrist is rotated. I will measure how gripper yaw depends on q7, the normalisation spread of the wrist-related inputs, and counterfactually rotate the wrist inputs (joint 7 position, cos and sin, and both eef quaternions) by ±10-40° on recorded observations to see how much the actions change. If the arm and gripper actions barely change, yaw alignment is viable. If they change a lot, the alignment would need those inputs neutralised, or it is too risky without a simulator.

```python
X=Otr.reshape(-1,60); gy=yaw_of(X[:,48:52]); q7=X[:,16]
cf7=np.polyfit(q7,np.unwrap(gy),1); print("gripper yaw vs q7 slope %.3f, offset %.3f rad; q7 range %.3f..%.3f, gy range deg %.1f..%.1f"%(cf7[0],cf7[1],q7.min(),q7.max(),np.degrees(gy.min()),np.degrees(gy.max())))
sd=np.sqrt(NORM['obs_var']+NORM['epsilon']); print("clip_obs",NORM['clip_obs'])
for nm_ in ['joint_pos','joint_pos_cos','joint_pos_sin','eef_quat','eef_quat_site']:
    sl_=OBS_FIELDS[nm_]; print(nm_, "mean",np.round(NORM['obs_mean'][sl_],3)," sd",np.round(sd[sl_],4))
def qmul_(a,b):
    x1,y1,z1,w1=np.moveaxis(a,-1,0); x2,y2,z2,w2=np.moveaxis(b,-1,0)
    return np.stack([w1*x2+x1*w2+y1*z2-z1*y2, w1*y2-x1*z2+y1*w2+z1*x2, w1*z2+x1*y2-y1*x2+z1*w2, w1*w2-x1*x2-y1*y2-z1*z2],-1)
def rotate_wrist(O, dq):  # rotate joint 7 by dq rad; gripper yaw changes by slope*dq about world z
    Oc=O.copy(); Oc[...,16]+=dq; Oc[...,23]=np.cos(Oc[...,16]); Oc[...,30]=np.sin(Oc[...,16])
    ang=cf7[0]*dq; qz=np.array([0,0,np.sin(ang/2),np.cos(ang/2)])
    for sl_ in (slice(48,52),slice(52,56)):
        Oc[...,sl_]=qmul_(np.broadcast_to(qz,Oc[...,sl_].shape),Oc[...,sl_])
    return Oc
Xs=Otr[:,::5].reshape(-1,60); a0=policy_act(Wor,Xs)
for deg in [-40,-25,-10,10,25,40]:
    a1=policy_act(Wor,rotate_wrist(Xs,np.radians(deg)))
    print(f"wrist {deg:+3d}deg: mean|da| arm {np.abs(a1[:,:7]-a0[:,:7]).mean():.3f} (per joint {np.round(np.abs(a1[:,:7]-a0[:,:7]).mean(0),2)}) a7 {np.abs(a1[:,7]-a0[:,7]).mean():.3f} mean a6 shift {np.mean(a1[:,6]-a0[:,6]):+.3f}")
print("typical |a| arm", np.abs(a0[:,:7]).mean().round(3))
```