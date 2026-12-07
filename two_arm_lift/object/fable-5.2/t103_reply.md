HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m, handles 2.8 cm higher and 1.4 cm further out), so the policy's fixed-timing shoulder descent lands the open gripper on the rim/bar top before it is horizontally aligned (stall), and its absolute hold height leaves the taller pot's bottom too close to the 10 cm threshold; a residual weak bin (robot1, yaw ≥ 40°) comes from the wider body under its outer finger.

The rebuilt weights equal the saved ones exactly (zero difference in all six tensors), so the submission is reproducible from its components: B from `build_B` on the original weights, then A with the stored direction and strengths 3.03 / 1.41. Robot1's 1.4117 is within 1e-5 of the midpoint between 1.2200 and its all-yaw median early drive of 1.6033 on recorded target states; it sits between the negative-yaw median (about 1.1) and the all-yaw median (about 1.6-1.7), which is the range where robot1's delay is actually needed. That still leaves `best_1` (1.97, one rule for both robots) as an equally good candidate on the 100 starts I have used for everything so far. To separate them, and to check the result on states that played no part in calibration, I want to score both on freshly drawn initial states: new pot positions, yaws and arm noise, including somewhat wider ranges than the task specifies. For that I need to generate consistent observations from scratch, so I will first inspect the helper that rebuilds a robot's observation fields from joint angles, and the statistics of the recorded initial states (home pose, pot quaternion convention, gripper fields).

```python
import numpy as np
for nme in ['rebuild_robot_fields', 'move_robot', 'build_obs', 'yaw_of', 'yaw_rel']:
    try:
        src_ = _insp.getsource(globals()[nme]); print(f'===== {nme} ({len(src_)} chars) =====\n{src_[:1500]}')
    except Exception as ex_:
        print(nme, 'no source', ex_)
I0 = init_R.astype(float)
print('pot_pos mean', np.round(I0[:, 0:3].mean(0), 4), 'min', np.round(I0[:, 0:3].min(0), 4), 'max', np.round(I0[:, 0:3].max(0), 4))
print('pot_quat examples (x,y,z,w):', np.round(I0[:3, 3:7], 4), '| yaw_rel examples', np.round(yy[:3], 1))
for r in (0, 1):
    q_ = I0[:, OBS_FIELDS[f'robot{r}_joint_pos']]
    print(f'robot{r} home joints mean', np.round(q_.mean(0), 4), 'sd', np.round(q_.std(0), 4))
    print(f'   joint vel max |.| {np.abs(I0[:, OBS_FIELDS[f"robot{r}_joint_vel"]]).max():.4f} acc max |.| {np.abs(I0[:, OBS_FIELDS[f"robot{r}_joint_acc"]]).max():.4f} gripper qpos {np.round(I0[0, OBS_FIELDS[f"robot{r}_gripper_qpos"]], 4)} qvel {np.round(I0[0, OBS_FIELDS[f"robot{r}_gripper_qvel"]], 4)} | qpos sd {I0[:, OBS_FIELDS[f"robot{r}_gripper_qpos"]].std(0)}')
    print(f'   eef_quat ex {np.round(I0[0, OBS_FIELDS[f"robot{r}_eef_quat"]], 4)} eef_quat_site ex {np.round(I0[0, OBS_FIELDS[f"robot{r}_eef_quat_site"]], 4)}')
print('handle0 - pot (pot frame) ex:', np.round(np.einsum('ji,j->i', quat_to_mat(I0[0, 3:7]), I0[0, 7:10] - I0[0, 0:3]), 4), '| handle1:', np.round(np.einsum('ji,j->i', quat_to_mat(I0[0, 3:7]), I0[0, 10:13] - I0[0, 0:3]), 4))
```