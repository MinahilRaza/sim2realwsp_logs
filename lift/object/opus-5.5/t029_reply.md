HYPOTHESIS: The target cube is larger and much heavier. About half of the ~0.9 cm carry sag is the extra weight (load 0.069 vs feedback gain ≈0.15/cm). The rest comes from carry-state inputs that the bigger cube changes and the policy reads as "lift less", partly the wider finger reading.

A global finger-reading recalibration is not viable. Shifting the gripper_qpos reading by 3.5 mm changes approach-phase arm actions by 0.047-0.068 on average, so the policy uses the finger inputs throughout the task and approach behaviour would change. It also adds only +0.016 lift in carry. I will drop that idea. Before choosing how to close the remaining half of the gap, I will attribute the ~0.07 lower lift of target carry states (at equal height) to input groups. On target carry states I will shift one input group at a time by the mean training-minus-target carry difference (gripper_qpos, gripper_to_cube, cube_quat, eef_quat/eef_quat_site, joint_vel/acc, gripper_qvel) and measure the lift change. A single dominant group tied to cube size or grasp geometry would point to one specific reading pathway. Small, scattered contributions would argue for addressing the remaining sag in the anticipation itself rather than in the input reading.

```python
Og_c=tg['obs'].reshape(-1,60)[Pfg.reshape(-1)==2]; Ot_c=tr['obs'].reshape(-1,60)[Pft.reshape(-1)==2]
diff=Ot_c.mean(0)-Og_c.mean(0)
L0=lift(policy_act(W0o,Og_c)).mean()
groups={'gripper_qpos':OBS_FIELDS['gripper_qpos'],'gripper_to_cube_pos':OBS_FIELDS['gripper_to_cube_pos'],'cube_quat':OBS_FIELDS['cube_quat'],
        'eef_quat':OBS_FIELDS['eef_quat'],'eef_quat_site':OBS_FIELDS['eef_quat_site'],'joint_vel':OBS_FIELDS['joint_vel'],'joint_acc':OBS_FIELDS['joint_acc'],
        'gripper_qvel':OBS_FIELDS['gripper_qvel'],'cube_pos':OBS_FIELDS['cube_pos'],'eef_pos':OBS_FIELDS['eef_pos'],'joints(q,cos,sin)':slice(10,31)}
print('mean target-carry lift %.4f'%L0)
for nm,sl in groups.items():
    X=Og_c.copy(); X[:,sl]+=diff[sl]
    print(f'{nm:22s} mean diff (train-target) {np.round(diff[sl],4)}  dLift {lift(policy_act(W0o,X)).mean()-L0:+.4f}')
X=Og_c.copy(); X+=diff; print('all groups: dLift %+.4f'%(lift(policy_act(W0o,X)).mean()-L0))
```