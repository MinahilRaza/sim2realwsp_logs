HYPOTHESIS: the handle-turning physics is unchanged; the target differs in some early-contact/approach dynamics (gripper or arm response), which makes the policy's grasp of the handle fail more often (eef stuck at a ~2 cm offset) — a failure mode that already exists in training (6%) but is amplified.

The turning-phase statistics are essentially identical between environments for successful episodes (handle speed ≈0.015 rad/step, same per-joint tracking gains), so the handle is not harder to turn. The difference is in whether the eef ends up correctly on the lever: in target eps 5, 14 (and slowly in 2, 13) the arm settles at a fixed offset from the handle with a jammed finger and the policy cannot recover — the same stuck mode seen in training eps 9 and 11. So I must find the physical change that triggers that mode more often: I will inspect the very first divergences (steps 0–6) in joint_acc, joint_vel, gripper_qvel for the same actions, to see whether the arm or the gripper responds differently (e.g. different gripper speed/friction, different joint damping or control timing) in free space.

```python
for e in [2, 0]:
    print(f'=== ep{e}')
    for t in range(0, 8):
        print(f't{t} a7 {atr[e][t,7]:+.2f} a[:7] {atr[e][t,:7].round(2)}')
        print('   jacc tr', fld(otr[e], 'joint_acc')[t].round(4), ' tg', fld(otg[e], 'joint_acc')[t].round(4))
        print('   gq   tr', fld(otr[e], 'gripper_qpos')[t].round(5), fld(otr[e], 'gripper_qvel')[t].round(5), ' tg', fld(otg[e], 'gripper_qpos')[t].round(5), fld(otg[e], 'gripper_qvel')[t].round(5))
```