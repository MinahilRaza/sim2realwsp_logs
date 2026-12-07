HYPOTHESIS: In the target environment the cube position observation seems corrupted by a bias of about +1 cm in x plus random noise of a few mm per axis, so gripper_to_cube_pos is misleading as well.

At step 0 the target cube_pos minus the training cube_pos is +0.0048 to +0.0161 m in x (mean ≈ +1.0 cm), ±0.9 cm in y and ±0.8 cm in z. Those z values (0.823–0.837) are physically implausible for a cube resting on the table, so this looks like observation corruption rather than a real displacement. The quaternion and all arm observations are identical. gripper_to_cube_pos stays exactly cube_pos − eef_pos in both environments, so it inherits the same corruption. Now I'll check how the corruption behaves over time while the cube is still at rest (early steps, before contact). Constant per episode would mean a fixed offset; changing every step would mean per-step noise; drifting would mean something else. I'll also check whether the cube's physical position, inferred from where the gripper ends up grasping, matches the training episode. A stable +1 cm x bias with per-step noise would confirm a sensor bias+noise; a constant per-episode offset that the gripper physically follows would instead mean real placement differences.

```python
# cube_pos over early steps (cube should be at rest before gripper arrives)
for e in [0,3,6,13]:
    print('ep',e)
    print(' train', o_tr[e,:12:2,cp].round(4).tolist())
    print(' target', o_tg[e,:12:2,cp].round(4).tolist())
# step-to-step std of cube pos in first 20 steps
st_tr = np.diff(o_tr[:,:20,cp],axis=1).std(axis=(0,1)); st_tg = np.diff(o_tg[:,:20,cp],axis=1).std(axis=(0,1))
print('step diff std first 20 steps train', st_tr, 'target', st_tg)
# offset target-train over first 30 steps: mean and std per episode
off = o_tg[:,:30,cp]-o_tr[:,:30,cp]
print('per-episode mean offset (first 30)\n', off.mean(1)); print('per-episode std over time\n', off.std(1))
```