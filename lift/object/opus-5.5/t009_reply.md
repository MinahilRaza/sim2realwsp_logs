HYPOTHESIS: The target cubes are larger (half 2.4-2.5 cm). The policy's early close and stalled approach seem to come from the physical contact of the open fingers with the larger cube, not from reading the shifted absolute cube_z, since correcting cube_z barely changed the gripper command.

Two findings. First, gripper_to_cube_pos = cube_pos − eef_pos, so my dz correction had the wrong sign (I added the offset instead of subtracting it); I must redo it. Second, correcting both inputs did not reproduce the training gripper command at the last matched step (ep 18 step 74: target −0.025, "both corrected" −0.040, training −0.435). So other observation fields must already differ at that step, despite the eef positions agreeing within 0.5 mm. Most likely joint velocities or accelerations, from contact or from a finger touching the cube. Next I will list, per observation field, the largest normalised difference between target and training at steps 70-76 of ep 18, and per step find the first step where any field other than cube_pos/gripper_to_cube differs. If joint_acc/joint_vel or cube_quat differ at step 74, the gripper jump is a reaction to physical contact.

```python
e=18
ot=tg['obs'][e]; orr=tr['obs'][e]
xs=(ot-orr)/s
for t in range(70,77):
    d={k:np.abs(xs[t,sl]).max() for k,sl in OBS_FIELDS.items()}
    print(t, {k:round(float(v),3) for k,v in d.items()})
# first divergence step per episode (excluding cube_pos and g2c fields)
mask=np.ones(60,bool); mask[0:10]=False
fd=[]
for e in range(20):
    xs=np.abs((tg['obs'][e]-tr['obs'][e])/s)[:,mask].max(1)
    fd.append(int(np.argmax(xs>0.05)))
print('first non-cube divergence step', fd)
```