HYPOTHESIS: unknown (divergence starts in free space at step 2–4 in joint velocities, so arm/controller dynamics differ; door also drifts back after opening in target)

The door drifts back after opening in the target (ep 1: 0.302→0.271) while in training it holds, and the first deviations appear in joint velocities/gripper at steps 2–4 before any contact, so the robot's response to the same commanded targets differs (e.g. lower controller gain, more joint damping/friction, slower gripper), which would also make it pull less hard. I will now quantify the free-space response: for the first ~30 steps with identical actions, compare joint velocities and the realised joint displacement per step relative to the commanded 0.05·a, and compare gripper finger closing speed. A consistent scale factor (e.g. target velocity ≈ k× train velocity for the same command) would identify the change.

```python
np.set_printoptions(precision=4, suppress=True, linewidth=200)
e=0
o1,o2,a1,a2 = tr['obs'][e], tg['obs'][e], tr['actions'][e], tg['actions'][e]
print('step | act same? | joint_vel tr | joint_vel tg')
for t in range(0,12):
    print(t, np.allclose(a1[t],a2[t]), np.round(o1[t,35:42],3), np.round(o2[t,35:42],3))
print('gripper qpos tr', np.round(o1[:12,60],4)); print('gripper qpos tg', np.round(o2[:12,60],4))
print('gripper action tr', np.round(a1[:12,7],2)); print('gripper action tg', np.round(a2[:12,7],2))
# realized displacement vs commanded over first 30 steps, all episodes
num=np.zeros(7); den=np.zeros(7); num2=np.zeros(7)
for e in range(20):
    o1,o2,a1 = tr['obs'][e], tg['obs'][e], tr['actions'][e]
    for t in range(0,25):
        dq1 = o1[t+1,14:21]-o1[t,14:21]; dq2 = o2[t+1,14:21]-o2[t,14:21]
        cmd = 0.05*a1[t,:7]
        num += dq1*cmd; num2 += dq2*cmd; den += cmd*cmd
print('train: realized dq per commanded (least-squares scalar per joint):', np.round(num/den,3))
print('target:', np.round(num2/den,3))
```