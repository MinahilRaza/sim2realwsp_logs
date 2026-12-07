HYPOTHESIS: Weaker joint stiffness and latency in the target let handle-contact forces drive the arm's elbow-swivel null space progressively during the turn; the policy reads the drifted posture through hypersensitive normalised orientation/joint-angle inputs as the "pull" phase and cuts joint-1 effort before the latch releases.

Attenuating the quaternion pathway restores turning effort on the stall observations (a[1] 0.11 → 0.43/0.63/0.80 at s = 0.5/0.25/0) at the cost of MAE 0.06-0.13 on training approach actions; to judge whether that cost is tolerable I will compare it with the policy's own step-to-step action variability in training. I also want to know what distinguishes the failing target episodes early in the turn (handle 0.05-0.45) from the successful ones — actions, gripper state, joint velocities — because if a difference in commanded effort (e.g., lower a[2], the joint that resists the swivel) explains the faster drift, an output-gain fix would be a genuine alternative to evaluate rather than only the input-attenuation fix.

```python
# intrinsic action variability in training per phase
for k in ['approach', 'turn', 'release']:
    d = np.abs(A_tr[:, 1:, :] - A_tr[:, :-1, :])[pm_tr[k][:, 1:]]
    print(f'train {k}: mean |a_t - a_t-1| = {d.mean():.3f}, per action {d.mean(0).round(2)}')
# normalisation sd of posture features
sd = np.sqrt(NORM['obs_var'])
print('obs sd quats', sd[52:60].round(4)); print('obs sd joint_pos', sd[14:21].round(3)); print('obs sd cos', sd[21:28].round(3), 'sin', sd[28:35].round(3))
print('clip_obs', NORM['clip_obs'], 'eps', NORM['epsilon'])
# early-turn comparison between failing and successful target episodes
early = (O_tg[:, :, 13] > 0.05) & (O_tg[:, :, 13] < 0.45)
succ = tg['success'].astype(bool)
fail8 = ~succ.copy(); fail8[9] = False
def summarize(mask_eps, m):
    sel = m & mask_eps[:, None]
    return A_tg[sel].mean(0).round(2), O_tg[sel][:, 35:42].mean(0).round(3), O_tg[sel][:, 60:62].mean(0).round(4), O_tg[sel][:, 58].mean().round(4)
for nm, me in [('target succ', succ), ('target fail', fail8)]:
    a, v, g, q = summarize(me, early); print(nm, 'early-turn actions', a, 'jvel', v, 'grip', g, 'quat_site2', q)
etr = (O_tr[:, :, 13] > 0.05) & (O_tr[:, :, 13] < 0.45)
print('train       early-turn actions', A_tr[etr].mean(0).round(2), 'jvel', O_tr[etr][:, 35:42].mean(0).round(3), 'grip', O_tr[etr][:, 60:62].mean(0).round(4), 'quat_site2', O_tr[etr][:, 58].mean().round(4))
# time spent in early turn
for nm, me in [('succ', succ), ('fail', fail8)]:
    print(nm, 'steps in early turn per ep', early[me].sum(1))
print('train steps in early turn per ep (mean)', etr.sum(1).mean().round(1))
```