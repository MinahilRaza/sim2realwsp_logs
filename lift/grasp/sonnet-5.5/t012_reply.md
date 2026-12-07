HYPOTHESIS: the target has a small physical parameter change that is already present in free-space motion, but its effect only becomes decisive at contact with the cube.

The closing is identical to 4 decimals until the fingers touch the cube (about step 90), and then q56/q57 deviate by 0.0002-0.001, so contact dynamics differ. But the first action difference above 1e-6 appears at step 1, so the sim differs very slightly from the start. I'll look at the earliest steps: per-joint obs differences (position, velocity, acceleration) between matched episodes, and what they scale with (velocity, gravity direction, action).

```python
np.set_printoptions(linewidth=220, suppress=False, precision=5)
d = O_tg - O_tr
# per field max abs diff over first 6 steps, aggregated across episodes
for t in range(1,8):
    print('t',t, {k: float(np.abs(d[:,t,s]).max()) for k,s in OBS_FIELDS.items() if k in ('joint_pos','joint_vel','joint_acc','gripper_qpos','gripper_qvel')})
# per-joint at t=3: diff in joint_acc vs joint_vel, action
t=3
print('acc diff per joint, mean over eps', d[:,t,38:45].mean(0), ' std', d[:,t,38:45].std(0))
print('vel diff per joint, mean over eps', d[:,t,31:38].mean(0))
# sign of diff relative to velocity: regress diff of joint_vel on velocity and action over steps 2..30
for j in range(7):
    y = d[:,2:30,31+j].ravel()
    X = np.stack([O_tr[:,2:30,31+j].ravel(), A_tr[:,1:29,j].ravel()],1)
    c,*_ = np.linalg.lstsq(X,y,rcond=None)
    print('joint',j,'dvel ~ c_v*vel + c_a*act:', c, ' |dvel| mean', np.abs(y).mean())
```