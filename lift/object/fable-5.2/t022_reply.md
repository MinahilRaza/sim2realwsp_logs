HYPOTHESIS: The target cube is about 17% larger and 4.8 times heavier; three effects of modest size add up to a hover about 1 cm lower (load against the policy's finite-gain height feedback, posture following the wider finger opening, cube sitting lower in the fingers), which leaves the cube at the edge of the 0.84 m success height; in addition the policy corrects only about 60% of the cube's sideways (y) displacement before descending, an offset the 4.2 cm training cube tolerated but the 4.9 cm cube does not, so a finger lands on the cube when the cube lies far to the +y side.

The approach analysis explains the second failure. The fingers close along world y, and the sideways offset between grip site and cube just before contact is almost a fixed fraction of the cube's y position (correlation 0.98, slope 0.38 in training). In the target, every episode with the cube more than 1.8 cm to the +y side (episodes 2, 6, 16, 18) had the grip site 1.4-1.6 cm off and touched the cube early, at an end-effector height of about 0.86 m; one never recovered and the others lifted 50-190 steps late. With fingers 4 cm from the centre line and a 1.5 cm offset, the near finger is 2.5 cm from the cube centre, which clears a 2.1 cm half-width but not a 2.45 cm one. The trace of episode 2 suggests why the offset persists: the base joint command is only about 0.06 for a 1.5-2 cm error, so the sideways correction converges with a time constant of roughly 66 steps, longer than the reach. I will now measure that sideways feedback directly with forward passes on recorded reach states: which readings drive it (gripper-to-cube y, cube y, end-effector y) and how strong the response is, and whether scaling the gripper-to-cube y reading would raise it proportionally. If the sideways command is mainly a weak proportional response to gripper-to-cube y, increasing how strongly that reading is used is a justified second edit.

```python
# reach-phase Jacobian (regression on reach steps 30..75 of both envs)
reach_mid_tr = ph_tr[0].copy(); reach_mid_tr[:, :30] = False
reach_mid_tg = ph_tg[0].copy(); reach_mid_tg[:, :30] = False
allm_r = np.concatenate([reach_mid_tr, reach_mid_tg], 0)
Jp_r, r2pr = reg_map(allo, allm_r, slice(10, 17), slice(45, 48))
print('reach Jacobian r2', r2pr.round(3)); print(Jp_r.round(3))
Jy_r = Jp_r[1]; Jx_r = Jp_r[0]; Jz_r = Jp_r[2]

obs_r_tr = tr['obs'][reach_mid_tr]; obs_r_tg = tg['obs'][reach_mid_tg]
a_r = np.clip(policy_forward(W, obs_r_tr)[-1], -1, 1)
cy = a_r[:, :7] @ Jy_r
print('\nreach states (t>=30, before contact), train: n=%d' % len(obs_r_tr))
print('lateral command c_y = Jy.a : regression on g2c_y: slope %.2f per m (corr %.3f); mean a0 vs g2c_y slope %.2f (corr %.3f)' % (
    np.polyfit(obs_r_tr[:, 8], cy, 1)[0], np.corrcoef(obs_r_tr[:, 8], cy)[0, 1], np.polyfit(obs_r_tr[:, 8], a_r[:, 0], 1)[0], np.corrcoef(obs_r_tr[:, 8], a_r[:, 0])[0, 1]))
# steady-state lateral speed per unit command: dy/step = 0.0078 * c_y  (alpha/(1-20*beta))
gain_ss = (res['free_train'][:, 0] / (1 - 20 * res['free_train'][:, 1]))
print('steady-state rad/step per unit action per joint:', gain_ss.round(4))

def lat_probe(Wd, obs, kind, d):
    o = obs.copy()
    if kind == 'g2c_y': o[:, 8] += d
    elif kind == 'cube_y': o[:, 1] += d
    elif kind == 'eef_y': o[:, 46] += d
    elif kind == 'cube displaced (cube_y+g2c_y)': o[:, 1] += d; o[:, 8] += d
    elif kind == 'hand displaced (eef_y, -g2c_y)': o[:, 46] += d; o[:, 8] -= d
    elif kind == 'hand displaced + joints':
        dq = np.linalg.pinv(Jp_r) @ np.array([0, d, 0])
        o[:, 10:17] += dq; o[:, 17:24] = np.cos(o[:, 10:17]); o[:, 24:31] = np.sin(o[:, 10:17]); o[:, 46] += d; o[:, 8] -= d
    a = np.clip(policy_forward(Wd, o)[-1], -1, 1)
    return a

kinds = ['g2c_y', 'cube_y', 'eef_y', 'cube displaced (cube_y+g2c_y)', 'hand displaced (eef_y, -g2c_y)', 'hand displaced + joints']
print('\ncounterfactual lateral response on train reach states (change in mean c_y, a0, a2 and descent command Jz.a for +-10 mm):')
for k in kinds:
    ap = lat_probe(W, obs_r_tr, k, 0.010); am = lat_probe(W, obs_r_tr, k, -0.010)
    d = (ap - am).mean(0) / 0.02
    print('  %-32s d c_y/dm %+7.2f | d a0/dm %+7.2f d a2/dm %+7.2f | d(Jz.a)/dm %+6.2f d(Jx.a)/dm %+6.2f | d a7/dm %+6.2f' % (k, (ap - am)[:, :7].mean(0) @ Jy_r / 0.02, d[0], d[2], (ap - am)[:, :7].mean(0) @ Jz_r / 0.02, (ap - am)[:, :7].mean(0) @ Jx_r / 0.02, d[7]))

# time course of |g2c_y| during reach: convergence
print('\nmean g2c_y by time for train episodes grouped by cube_y sign (|cube_y|>0.015):')
cyv = np.median(tr['obs'][:, 20:40, 1], 1)
for t in [0, 10, 20, 30, 40, 50, 60, 70, 75]:
    print('  t=%2d  cube_y>+1.5cm: g2c_y %.4f (eef_y %.4f) | cube_y<-1.5cm: g2c_y %+.4f (eef_y %+.4f) | a0 pos group %+.3f neg group %+.3f' % (t, tr['obs'][cyv > 0.015, t, 8].mean(), tr['obs'][cyv > 0.015, t, 46].mean(), tr['obs'][cyv < -0.015, t, 8].mean(), tr['obs'][cyv < -0.015, t, 46].mean(), tr['actions'][cyv > 0.015, t, 0].mean(), tr['actions'][cyv < -0.015, t, 0].mean()))
```