HYPOTHESIS: The target pot is larger (body half-size 0.084 m vs 0.07 m; rim and handle bars 2.8 cm higher, handles 1.4 cm farther from the centre), while the policy descends feed-forward along a path timed in absolute robot coordinates, so its open fingers reach the height of the rim and bar tops about 15 steps too early, before horizontal alignment is finished, land on top of the rim or a bar and stay pressed there; the absolute hold height also leaves too little lift clearance.

The first version of the free-space predictor is not good enough: the rebuilt observation at step 0 matches the recorded one, but replaying the original policy open-loop drifts 15 mm from the recorded path by step 10 and up to 30 mm by step 15, far more than the per-step joint residuals would explain. So some observation fields I rebuild must differ from what the network actually saw after step 0, and the policy reacts to them. The likely suspects are the gripper finger state, which I froze at its initial value although the gripper is commanded open at the start, and the joint acceleration field, whose fit was poor (residual 20-40% of its size). I will find the culprit with teacher-forced tests on recorded states: rebuild the observation from the recorded joint state while substituting one field at a time (predicted acceleration, frozen gripper, recomputed quaternions) and measure how much the action changes. Whichever substitution reproduces the large action error is what the predictor must model better.

```python
def teacher_obs(rec, t, acc_mode='rec', grip_mode='rec', prev=None):
    st = {}
    for r in (0, 1):
        q = rec[:, t, F[f'robot{r}_joint_pos']]; v = rec[:, t, F[f'robot{r}_joint_vel']]
        if acc_mode == 'rec': ac = rec[:, t, F[f'robot{r}_joint_acc']]
        elif acc_mode == 'pred':
            vp = rec[:, t-1, F[f'robot{r}_joint_vel']]; dp = 0.05 * prev[:, 8*r:8*r+7]; ac = RESP[r][:, 4] * vp + RESP[r][:, 5] * dp
        elif acc_mode == 'zero': ac = 0 * v
        if grip_mode == 'rec': g4 = np.concatenate([rec[:, t, F[f'robot{r}_gripper_qpos']], rec[:, t, F[f'robot{r}_gripper_qvel']]], 1)
        elif grip_mode == 'frozen': g4 = np.concatenate([rec[:, 0, F[f'robot{r}_gripper_qpos']], 0 * rec[:, 0, F[f'robot{r}_gripper_qvel']]], 1)
        elif grip_mode == 'qvel0': g4 = np.concatenate([rec[:, t, F[f'robot{r}_gripper_qpos']], 0 * rec[:, 0, F[f'robot{r}_gripper_qvel']]], 1)
        st[r] = (q, v, ac, g4, rec[:, t, F[f'robot{r}_eef_quat']])
    return build_obs(rec[:, t, :19].copy(), st)

print('gripper qpos at t=0,1,2,3,5,8 (train mean) r0:', [obs_tr[:, t, 65].mean().round(4) for t in (0, 1, 2, 3, 5, 8)], ' qvel:', [obs_tr[:, t, 67].mean().round(4) for t in (0, 1, 2, 3, 5, 8)])
print('gripper cmd r0 t=0..5:', act_tr[:, :6, 7].mean(0).round(2), ' r1:', act_tr[:, :6, 15].mean(0).round(2))
print('\nteacher-forced action error (rms over joints/episodes, in action units) by substitution; rec = TRAIN')
for t in (1, 3, 6, 10, 15, 20):
    a_rec = act_tr[:, t]
    row = []
    for am, gm in (('rec', 'rec'), ('pred', 'rec'), ('zero', 'rec'), ('rec', 'frozen'), ('rec', 'qvel0')):
        o = teacher_obs(obs_tr, t, am, gm, prev=act_tr[:, t-1]); a = policy_act(W_orig, o)
        row.append(f'{am}/{gm}: {np.sqrt(((a - a_rec)**2).mean()):.3f}')
    # also the pot fields: is the pot static in early steps?
    print(f' t={t:2d} ', ' | '.join(row), f' | pot moved since t=0 (max mm): {np.abs(obs_tr[:, t, :13] - obs_tr[:, 0, :13]).max()*1000:.2f}')
# one-step joint prediction error at later steps (free space?)
for r in (0, 1):
    for t0 in (0, 5, 10, 15, 20):
        q = obs_tr[:, t0, F[f'robot{r}_joint_pos']]; v = obs_tr[:, t0, F[f'robot{r}_joint_vel']]; d = 0.05 * act_tr[:, t0, 8*r:8*r+7]
        qp = q + RESP[r][:, 0] * d + RESP[r][:, 1] * v; vp = RESP[r][:, 2] * v + RESP[r][:, 3] * d
        print(f'robot{r} t={t0}: one-step q err rms {np.sqrt(((qp - obs_tr[:, t0+1, F[f"robot{r}_joint_pos"]])**2).mean()):.5f} rad, v err rms {np.sqrt(((vp - obs_tr[:, t0+1, F[f"robot{r}_joint_vel"]])**2).mean()):.4f}; acc rec rms {np.sqrt((obs_tr[:, t0+1, F[f"robot{r}_joint_acc"]]**2).mean()):.3f}')
```