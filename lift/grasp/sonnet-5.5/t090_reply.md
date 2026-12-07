HYPOTHESIS: In the target, tilted cubes put the policy into a frozen state because the tilt (cube_quat x and y) and the cube's displaced position and offset inputs are far from anything seen in normal lifts, so the arm stops lifting; I now need to find which input group blocks the lift.

Run 88 showed that in the frozen steps (ep 16: 310 steps, ep 18: 193 steps) the arm action is tiny (0.07) and slightly points down (cos -0.83 with the normal lift direction). Zeroing joint_acc, joint_vel or gripper_qvel changes nothing, so those contact signals are not what holds it frozen. Setting the cube quaternion upright raises the arm action to 0.2 and turns it upward (projection +0.11), but that is still weak compared with a normal lift (0.69). So the quaternion matters, but it is not the only blocker. I will swap each input group from a normal pre-lift reference state (the mean of training states two steps before lift onset) into the frozen states and measure the projection of the arm action on the lift direction. A group whose swap restores a strong lift is a cause. I also test combinations of cube_pos, cube_quat and gripper_to_cube, since a tilted cube changes all three together.

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
F = OBS_FIELDS
W = current_weights()
# reference states: train clean lifts, 2 steps before lift onset
ref = []
for e in range(100):
    i = np.where(TR_A[e, :, 7] > 0)[0]; j = np.where(TR_O[e, :, 2] > 0.84)[0]
    if len(i) and len(j) and 20 < i[0] < 120 and j[0] < 140 and j[0] > i[0] + 10:
        ref.append(TR_O[e, j[0]-2])
ref = np.array(ref); ref_mean = ref.mean(0)
print("n ref", len(ref))
a_ref = policy_act(W, ref)
print("reference actions: arm proj on lift dir", (a_ref[:, :7].mean(0) @ lv) / np.linalg.norm(lv), " |a|", np.abs(a_ref[:, :7]).mean(), "a7", a_ref[:, 7].mean())
SDv = np.sqrt(NORM['obs_var'] + NORM['epsilon'])
# compare frozen vs ref in sigma units by group
print("group: frozen mean - ref mean (sigma units, abs mean)")
groups = ['cube_pos','cube_quat','gripper_to_cube_pos','joint_pos','joint_pos_cos','joint_pos_sin','joint_vel','joint_acc','eef_pos','eef_quat','eef_quat_site','gripper_qpos','gripper_qvel']
for g in groups:
    d = (O_fr[:, F[g]].mean(0) - ref_mean[F[g]]) / SDv[F[g]]
    print(f"  {g:22s}", np.round(d, 2))
def proj(O2):
    a = policy_act(W, O2)
    return (a[:, :7].mean(0) @ lv) / np.linalg.norm(lv), np.abs(a[:, :7]).mean(), a[:, 7].mean()
print("original frozen", proj(O_fr))
for g in groups:
    O2 = O_fr.copy(); O2[:, F[g]] = ref_mean[F[g]]
    print(f"swap {g:22s} proj/|a|/a7", np.round(proj(O2), 3))
combos = {'pos+quat': ['cube_pos','cube_quat'], 'quat+g2c': ['cube_quat','gripper_to_cube_pos'], 'pos+quat+g2c': ['cube_pos','cube_quat','gripper_to_cube_pos'],
          'pos+quat+g2c+gripq': ['cube_pos','cube_quat','gripper_to_cube_pos','gripper_qpos','gripper_qvel'],
          'all joint+eef': ['joint_pos','joint_pos_cos','joint_pos_sin','eef_pos','eef_quat','eef_quat_site']}
for k, gs in combos.items():
    O2 = O_fr.copy()
    for g in gs: O2[:, F[g]] = ref_mean[F[g]]
    print(f"combo {k:22s}", np.round(proj(O2), 3))
```