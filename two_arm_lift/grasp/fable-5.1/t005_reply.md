HYPOTHESIS: Robot0's gripper is slower/weaker in the target, so robot0's grasp is marginal (grasp0 flag mostly off during the hold, grip site 2 cm further from the handle); during the long hold the observation drifts into a regime where the policy itself opens both grippers and releases the pot.

The failures are not simple slips: in seeds 73, 79 and 56 the pot is held above 10 cm for 50-250 steps, then both gripper commands flip to -1 (open) and the pot falls (seed 79: to the floor, z = 0.07). So the policy actively releases. In the target hold phase grasp0 is off and d0 ≈ 0.021-0.025 m (train: 0.011-0.018), i.e. robot0 holds the handle off-centre. I will now zoom in on the steps just before release in seed 79 (steps 270-330) to find which observation channel changes (pot tilt, finger positions, eef pose, joint velocities), and I will compare the same quantities in the matched training episode where the hold persists. This should reveal the input pathway driving the release decision.

```python
def quat_tilt(q):  # q = x,y,z,w ; angle between body z-axis and world z
    x,y,z,w = q[...,0],q[...,1],q[...,2],q[...,3]
    # third column of rotation matrix, z-component: 1 - 2(x^2+y^2)
    cz = 1 - 2*(x**2 + y**2)
    return np.degrees(np.arccos(np.clip(cz,-1,1)))
j = list(seeds_tg).index(79)
o = tg['obs'][j]; a = tg['actions'][j]
print('TARGET seed 79: step a0grip a1grip tilt potz  g0q g0qv  g1q  eef0z eef1z  d0 d1  r0jvel_norm r1jvel_norm')
for t in range(282, 326, 2):
    print(f"{t:4d} {a[t,7]:6.2f} {a[t,15]:6.2f} {quat_tilt(fld(o,'pot_quat')[t]):6.1f} {fld(o,'pot_pos')[t,2]:.3f} {fld(o,'robot0_gripper_qpos')[t,0]:.4f} {fld(o,'robot0_gripper_qvel')[t,0]:7.4f} {fld(o,'robot1_gripper_qpos')[t,0]:.4f} {fld(o,'robot0_eef_pos')[t,2]:.3f} {fld(o,'robot1_eef_pos')[t,2]:.3f} {np.linalg.norm(fld(o,'gripper0_to_handle0')[t]):.3f} {np.linalg.norm(fld(o,'gripper1_to_handle1')[t]):.3f} {np.linalg.norm(fld(o,'robot0_joint_vel')[t]):.3f} {np.linalg.norm(fld(o,'robot1_joint_vel')[t]):.3f}")
# also the arm actions
print('arm actions robot0 and robot1 around release')
for t in range(296, 316, 2):
    print(t, a[t,:7].round(2), a[t,8:15].round(2))
```