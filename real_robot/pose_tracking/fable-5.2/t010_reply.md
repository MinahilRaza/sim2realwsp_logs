HYPOTHESIS: The robot's slow command path (10 Hz sends, 0.2 s trajectories, about 9% slower loop) adds lag that the policy's feedback around the goal cannot tolerate, so the arm reaches goals 1-3 and then oscillates around them instead of holding; goal 0 separately stops about 0.07 m short in both environments.

The comparison confirms the failure mode: in the target rollouts for goals 1-3 the fingertip gets within 0.012-0.04 m of the goal but its speed over the last second averages 0.2-0.4 m/s and peaks at 0.3-1.0 m/s, while the matching training rollouts end at 0.03-0.04 m/s. Two more things stand out. First, even in training the fingertip settles 0.04-0.05 m from the goal, right at the 0.05 m success threshold, so the policy has a standing offset. Second, goal 0 stops at about 0.07 m in both environments, so it fails in training too and is not caused by the target environment. Only 19% of training rollouts latch the hold gate, so the gate is not what makes training succeed. Next I will examine the oscillation itself in one target rollout, step by step: distance, speed, the arm actions and the lag between the reference and the measured joints, to get its period, amplitude and which joints carry it.

```python
k = 1
d = logs[k]
n = int(LT[k])
q = d[[f'arm_q[{i}]' for i in range(6)]].values.astype(float)[:n]
qd = d[[f'arm_qd[{i}]' for i in range(6)]].values.astype(float)[:n]
refq = d[[f'arm_ref_q[{i}]' for i in range(6)]].values.astype(float)[:n]
goalq = d[[f'arm_ref_goal[{i}]' for i in range(6)]].values.astype(float)[:n]
des = d[[f'policy_arm_des[{i}]' for i in range(6)]].values.astype(float)[:n]
sent = d[[f'sent_arm[{i}]' for i in range(6)]].values.astype(float)[:n]
act = T['actions'][k][:n]
np.set_printoptions(precision=3, suppress=True, linewidth=250)
print('target rollout', k, 'goal', T['goal'][k], 'len', n)
print('step |  dist  speed | a0..a5 (policy out)                         | q-refq (rad) sh0 sh1 el0 el1 wr0 wr1          | sent-q')
for i in list(range(0, 120, 4)) + list(range(120, n, 6)):
    print(f'{i:4d} | {dT[k,i]:.3f} {vT[k,i]:.3f} | {np.array2string(act[i,:6], precision=2)} | {np.array2string(q[i]-refq[i], precision=3)} | {np.array2string(sent[i]-q[i], precision=3)}')
```