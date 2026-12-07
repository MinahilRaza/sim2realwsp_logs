HYPOTHESIS: The target pot is ~20% larger (wall/rim 1.4 cm further out, 2.8 cm higher). The policy's training absolute approach path reaches rim height ~3 cm too far inward relative to the bar, so the fingers jam on the rim and never close, and the hold height is marginal.

Run 50 shows the joint/FK model is accurate: open-loop replay with recorded actions errs by <0.5 cm through t=20 in training, and target replay diverges only after t≈15, when the rim contact happens. So the surrogate's closed-loop drift comes from observation fields it reproduces badly:
- eef_quat_site for robot0 (normalized error 1.8, likely a quaternion sign-convention flip),
- gripper qvel/qpos (1.4/0.3),
- joint velocity (0.46, probably joint 7).

I will fix these by (i) finding the sign rule of the recorded quaternions, (ii) using the per-joint fitted dynamics including the previous action, and (iii) refitting the gripper model with more terms. I will then re-validate the closed-loop surrogate; the goal is ≤1 cm median error through t=20 in training.

```python
for r in (0,1):
    for fld in ('eef_quat','eef_quat_site'):
        qq = Otr[:, :60, sl('robot%d_%s'%(r,fld))].reshape(-1,4)
        print(r, fld, "min/max per comp", np.round(qq.min(0),3), np.round(qq.max(0),3))
# gripper refit with richer model, per robot, free space
GM = {}
for r in (0,1):
    gq = sl('robot%d_gripper_qpos'%r); gv = sl('robot%d_gripper_qvel'%r)
    G = Otr[:, :, gq][..., 0]; GV = Otr[:, :, gv][..., 0]; GA = Atr[:, :, 8*r+7]
    m = (~Ptr[:, 1:-1, 2+r]) & (G[:, 1:-1] > 0.002) & (G[:, 1:-1] < 0.038); m[:, 14:] = False
    X = np.stack([GV[:, 1:-1][m], GA[:, 1:-1][m], GA[:, :-2][m], G[:, 1:-1][m], np.ones(m.sum())], 1)
    y1 = (G[:, 2:] - G[:, 1:-1])[m]; y2 = GV[:, 2:][m]
    c1 = np.linalg.lstsq(X, y1, rcond=None)[0]; c2 = np.linalg.lstsq(X, y2, rcond=None)[0]
    GM[r] = (c1, c2)
    print("gripper", r, "dq coef", np.round(c1,4), "R2", round(1-np.var(y1-X@c1)/np.var(y1),3), "| qvel coef", np.round(c2,4), "R2", round(1-np.var(y2-X@c2)/np.var(y2),3))
    print("   finger symmetry: corr(q0,-q1)", np.corrcoef(Otr[:, :30, gq][...,0].ravel(), -Otr[:, :30, gq][...,1].ravel())[0,1].round(4))
print("joint vel std (norm)", np.round(np.sqrt(NORM['obs_var'][sl('robot0_joint_vel')]),3), " gripper qvel std", np.round(np.sqrt(NORM['obs_var'][sl('robot0_gripper_qvel')]),4))
```