HYPOTHESIS: The target arm controller is delayed by 2 steps and about half as stiff (kp ≈ 20-24). This breaks the policy's fast self-feedback through joint_acc, joint_vel and gripper_qvel, and the resulting slow command oscillations swing the gripper and misplace the hand near the carton.

The gripper integrator model with a step of 0.25 per control step fits only moderately (R² of the finger change 0.76 in training, 0.82-0.85 in the target). It also does not clearly separate delay 0, 1 or 2 for the gripper. So my assumed constants (speed 0.01 per substep, 25 substeps, starting command 0) may be off, or the finger dynamics are not first order. These constants are remembered values, so I'll check them against the data before relying on them. I'll print, step by step, a7, sign(a7), finger 1 position and finger velocity for the first 20 steps and for a closing event in one training episode and the matched target episode. That should show the integrator's step size and the lag between a sign change of a7 and a change in finger acceleration. If the gripper also shows a clean 2-step lag in the target, I'll model it with the measured step size. If its lag differs from the arm's, the gripper may be unaffected and its oscillation would come purely from the policy's reaction to the arm.

```python
def grip_trace(obs, act, e, ts):
    f = obs[e,:,60]*1000; fv = obs[e,:,62]*1000
    for t in ts:
        print(f'  t{t:3d} a7 {act[e,t,7]:+.2f} sgn {int(np.sign(act[e,t,7])):+d}  f1 {f[t]:6.2f}mm  df {f[t+1]-f[t]:+6.2f}  f1vel {fv[t]:+7.1f}mm/s')
print('TRAIN ep0 start'); grip_trace(obs_tr, act_tr, 0, range(0,14))
print('TARGET ep0 start'); grip_trace(obs_tg, act_tg, 0, range(0,16))
print('TRAIN ep0 close'); grip_trace(obs_tr, act_tr, 0, range(66,82))
```