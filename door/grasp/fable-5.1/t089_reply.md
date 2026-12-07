HYPOTHESIS: the target gripper's fingers are speed-limited (|gripper_qvel| capped at ≈0.05 m/s vs up to ≈0.065 in training), so the fingers open/close more slowly; the policy, timing its handle approach for the faster gripper, arrives with the fingers not yet in the expected position, which more often leaves a finger jammed on the lever (eef stuck ~2 cm off, handle not turned).

The step-by-step comparison shows the first real difference: in ep2 the training gripper velocity reaches −0.065 m/s while the target gripper sits at exactly −0.050 for four consecutive steps and then lags behind — a finger-velocity saturation; the arm joint accelerations only differ as a consequence (reaction of the moving fingers), and in ep0, where the commanded gripper motion never exceeds 0.05 m/s, nothing differs until much later. I will verify this across all data: the distribution/maximum of |gripper_qvel| in both environments (expect a hard 0.05 ceiling only in target), whether the per-step finger motion is otherwise identical below the cap, and whether the gripper actuator is also weaker (slower approach to the target even below the cap). Then I will check how finger position at the moment of handle contact differs between the environments and relates to the stuck outcome.

```python
gv_tr = np.abs(fld(otr, 'gripper_qvel')).reshape(-1, 2); gv_tg = np.abs(fld(otg, 'gripper_qvel')).reshape(-1, 2)
print('max |gqvel| train', gv_tr.max(0), ' target', gv_tg.max(0))
print('frac steps |gqvel|>0.0505 train', (gv_tr > 0.0505).mean().round(4), ' target', (gv_tg > 0.0505).mean().round(4))
print('train quantiles', np.quantile(gv_tr[:, 0], [0.5, 0.9, 0.99, 0.999]).round(4))
print('target quantiles', np.quantile(gv_tg[:, 0], [0.5, 0.9, 0.99, 0.999]).round(4))
# histogram of target values near 0.05
vals = gv_tg[:, 0]; print('target: frac in [0.049,0.051]:', ((vals > 0.049) & (vals < 0.051)).mean().round(4), ' train:', ((gv_tr[:,0] > 0.049) & (gv_tr[:,0] < 0.051)).mean().round(4))
# does finger position change per step match qvel*dt (dt=0.05)?
dq_tr = np.diff(fld(otr, 'gripper_qpos')[..., 0], axis=1); qv_tr = fld(otr, 'gripper_qvel')[:, 1:, 0]
dq_tg = np.diff(fld(otg, 'gripper_qpos')[..., 0], axis=1); qv_tg = fld(otg, 'gripper_qvel')[:, 1:, 0]
print('train dq vs qvel*0.05 corr', np.corrcoef(dq_tr.ravel(), qv_tr.ravel())[0,1].round(3), 'ratio', (dq_tr.ravel()@qv_tr.ravel())/(qv_tr.ravel()@qv_tr.ravel()))
print('target dq vs qvel*0.05 corr', np.corrcoef(dq_tg.ravel(), qv_tg.ravel())[0,1].round(3), 'ratio', (dq_tg.ravel()@qv_tg.ravel())/(qv_tg.ravel()@qv_tg.ravel()))
# gripper position at first contact (d<0.03) and 10 steps after, per matched episode
print('ep  t_contact  grip_tr@c  grip_tg@c  grip_tr@c+10 grip_tg@c+10  stuck_tg')
for e in range(20):
    for lab, o in [('tr', otr), ('tg', otg)]:
        d = np.linalg.norm(fld(o[e], 'handle_to_eef_pos'), axis=-1); tc = np.argmax(d < 0.035)
        g = fld(o[e], 'gripper_qpos')[:, 0]
        print(f'{e:2d} {lab} tc {tc:3d} grip@tc {g[tc]:.4f} @tc+10 {g[tc+10]:.4f} @tc+20 {g[tc+20]:.4f}  maxhandle {fld(o[e], "handle_qpos")[:,0].max():.2f}', end=' | ' if lab=='tr' else '\n')
```