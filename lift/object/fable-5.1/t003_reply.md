HYPOTHESIS: the target cube is larger (its resting height is ~3-4 mm higher, consistent with half side ≈2.4-2.5 cm instead of 2.0-2.2 cm), so the gripper's learned approach/grasp geometry (approach height, finger closing) is slightly off and grasps fail or slip more often.

The initial cube z in training is 0.830-0.832 (table 0.80 + a 1 cm drop offset + half side 2.0-2.2 cm), while in the target it is 0.8340-0.8350 regardless of the matched training size — so the target cube appears to have a half side of about 2.4-2.5 cm (a different, narrow size range), i.e. the cube is about 20% bigger. I'll verify this by looking at the settled cube z after the drop (before any contact) in both environments, then trace the matched episodes over time (gripper-to-cube distance, eef z, gripper finger positions, cube z, gripper action) to see where the failing target episodes diverge: e.g. whether the fingers close on the cube too early/too high, whether the cube is pushed, or whether the wider cube prevents the gripper from closing enough to register a grasp. A larger settled cube z (~0.824-0.825 vs 0.820-0.822) would confirm the size hypothesis.

```python
# settled cube z (steps 5..15) and finger spread
for i in range(20):
    ztr = otr[i,5:15,2].mean(); ztg = otg[i,5:15,2].mean()
    print(i, 'settled z train %.4f target %.4f | half side est train %.4f target %.4f'%(ztr,ztg,ztr-0.80,ztg-0.80))
print('train all settled z range', otr[:,5:15,2].mean(1).min(), otr[:,5:15,2].mean(1).max())
# gripper qpos in training when holding the cube (last step of successful episodes)
succ_tr = tr['success'].astype(bool)
print('gripper_qpos at end (train succ):', otr[succ_tr,-1,56:58].mean(0), otr[succ_tr,-1,56:58].min(0), otr[succ_tr,-1,56:58].max(0))
succ_tg = tg['success'].astype(bool)
print('gripper_qpos at end (target succ):', otg[succ_tg,-1,56:58].mean(0))
print('gripper_qpos at end (target fail):', otg[~succ_tg,-1,56:58])
print('gripper_qpos at step0:', otr[0,0,56:58])
```