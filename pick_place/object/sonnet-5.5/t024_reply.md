HYPOTHESIS: The target carton is about 3.8 cm shorter (same width and floor). The policy's grasp is a fixed "plunge + close" programme whose clamp height ends up ~5 cm above the reported carton centre (≈ 0.93 m absolute), which on the shorter carton is at its tapered top, so grasps fail or depend on a chance retry.

At plunge onset the change in the downward command over the preceding 4 steps comes mostly from milk_to_eef_pos (reverting it removes 5.3 of the 7 mm/step increase), with smaller transient contributions from joint_acc and joint_vel. So the plunge is triggered by the carton's relative position, but earlier tests showed the vertical component of that position has a weak effect, so the trigger is probably horizontal alignment. To see the policy's actual control law, I'll map intended vertical motion and gripper pre-activation over a grid of relative carton positions (rx, ry, rz in the gripper frame), holding everything else at recorded approach observations. First I'll confirm the gripper z-axis points down, so rz ≈ height of the hand above the carton centre. If the plunge and close fire mainly when |rx|, |ry| shrink and are nearly flat in rz, the grasp height is not carton-referenced, and a fix must either create that dependence or shift the programme's absolute depth.

```python
R = Rr.from_quat(otr[:,60,O['eef_quat']]).as_matrix()
print('gripper axes in world (ep mean) x,y,z cols:\n', np.round(R.mean(0),2))
# grid over relative position at slow-approach samples (close-8) in training
Xb = np.stack([otr[e,t-8] for e,t in ec_tr if t>=8])
rel0 = Xb[:,O['milk_to_eef_pos']].copy()
print('rel at close-8 median', np.round(np.median(rel0,0),3))
def eval_rel(X, rel):
    Xs = X.copy(); Xs[:,O['milk_to_eef_pos']] = rel
    po = preout(Xs); a=np.clip(po,-1,1); q=Xs[:,O['joint_pos']]
    dp = fk_pos(q+0.05*a[:,:7])-fk_pos(q)
    return np.median(dp[:,2])*1000, np.median(po[:,7]), np.median(dp[:,0])*1000, np.median(dp[:,1])*1000
print('rz sweep (rx,ry kept):')
for rz in [0.02,0.03,0.04,0.05,0.06,0.07,0.08,0.10,0.12]:
    r = rel0.copy(); r[:,2]=rz; print(rz, np.round(eval_rel(Xb,r),2))
print('rx sweep:')
for rx in [-0.08,-0.06,-0.04,-0.02,0,0.02,0.04]:
    r = rel0.copy(); r[:,0]=rx; print(rx, np.round(eval_rel(Xb,r),2))
print('ry sweep:')
for ry in [-0.04,-0.02,0,0.02,0.04,0.06]:
    r = rel0.copy(); r[:,1]=ry; print(ry, np.round(eval_rel(Xb,r),2))
```