HYPOTHESIS: The target arm controller is delayed by 2 steps and about half as stiff, which breaks the policy's fine-positioning mechanism. In training it dithers its joint and gripper commands at period 2 (a sigma-delta-like self-feedback through joint_acc, joint_vel and gripper_qvel, whose duty cycle sets the fine motion). In the target that loop becomes a period-6 oscillation with a different average. The hand stalls off-target (2.8 cm lateral offset in episode 2) while the gripper closes anyway, and the fingers land on the carton top and topple it.

The trace of episode 2 is clear. In training the hand comes down centred over the carton (lateral offsets ≤ 1.4 cm, grip site 5.5 cm above the carton centre) before the fingers close to 45 mm. In the target the hand stalls at a 2.8 cm y-offset and 9 cm height for about 10 steps (speed 1.5-2 mm/step), the gripper closes to 35-44 mm at about the same step number as in training, and the fingers push the carton over (tilt 1.00 to 0.04 within 8 steps). To decide between restoring the self-feedback loop's behaviour and replacing it with a smooth equivalent, I need the loop gains. The first step is the plant part: how the observed joint_acc and joint_vel respond to the applied action in each environment. I'll fit acc[t+1] and qd[t+1] on qd[t] and the applied action (lag 0 in training, lag 2 in the target) per joint. I'll also compare these with the values the impedance model predicts (acc at the end of a step = kp·e - kd·qd). If the target's acc and vel responses per unit action come out at about 0.55-0.6 of training, then the policy's self-feedback is both delayed and weaker in the target, which tells me how much its gain differs.

```python
def accfit(obs, act, d, steps=slice(10,490)):
    qd = obs[:,:,OBS_FIELDS['joint_vel']]; acc = obs[:,:,OBS_FIELDS['joint_acc']]; idx=np.arange(steps.start, steps.stop)
    out=[]
    for j in range(7):
        a = np.clip(act[:, idx-d, j],-1,1).ravel()
        X = np.stack([qd[:, idx, j].ravel(), a],1)
        y = acc[:, idx+1, j].ravel()
        c,*_ = np.linalg.lstsq(X,y,rcond=None); out.append(list(c)+[1-(y-X@c).var()/y.var()])
    return np.array(out)
def acc_model(kp, kd):
    E = expm(np.array([[0,1],[-kp,-kd]])*0.05)
    # state (q-goal, qd): e0 = -0.05a ; acc_end = -kp*(q-goal)_end - kd*qd_end
    c_a = -kp*(E[0,0]*(-0.05)) - kd*(E[1,0]*(-0.05))
    c_qd = -kp*E[0,1] - kd*E[1,1]
    return round(c_qd,3), round(c_a,3)
print('model kp50:', acc_model(50, 2*np.sqrt(50)), ' kp24:', acc_model(24, 2*np.sqrt(24)))
print('TRAIN acc[t+1] ~ [qd, a[t]], R2\n', accfit(obs_tr[:20], act_tr[:20], 0).round(3))
print('TARGET acc[t+1] ~ [qd, a[t-2]], R2\n', accfit(obs_tg, act_tg, 2).round(3))
```