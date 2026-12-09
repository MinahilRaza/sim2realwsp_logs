HYPOTHESIS: The robot's slow command path (10 Hz sends, 0.2 s trajectories, about 9% slower loop) adds lag that the policy's feedback around the goal cannot tolerate, so the arm reaches goals 1-3 and then oscillates around them instead of holding; goal 0 separately stops about 0.07 m short in both environments.

The per-joint numbers show a consistent picture across all 15 target rollouts for goals 1-3: action swings are 4-7 times larger than in training (wrist roll a5 std 0.10-0.17 against 0.02; a2, a3, a4 about 0.04-0.07 against 0.008), and joint velocities are 5-10 times larger (wrist roll about 1.0 rad/s std against 0.13). The oscillation period is 0.20-0.24 s in every case, which is twice the 0.108 s interval between sent commands, so the swing alternates sign from one send to the next. Training already shows a small wrist roll oscillation (0.2 rad/s) at several goals, so this loop is marginal even there. Next I will print the wrist roll command path step by step over one oscillating stretch (action, filtered goal, reference, sent command, measured position and velocity, with the send instants marked) to see how the 10 Hz sampling and the 0.2 s look-ahead shape what reaches the arm.

```python
k = 1; d = logs[k]; n = int(LT[k]); j = 5
st = d['sent_arm_t'].values.astype(float)[:n]
newsend = np.r_[True, np.diff(st) != 0]
lt_ = d['loop_t'].values.astype(float)[:n]
cols = lambda nm: d[[f'{nm}[{i}]' for i in range(6)]].values.astype(float)[:n]
q = cols('arm_q'); qd_ = cols('arm_qd'); refq = cols('arm_ref_q'); refv = cols('arm_ref_v'); rgoal = cols('arm_ref_goal'); des = cols('policy_arm_des'); sent = cols('sent_arm')
print(f'joint {jn[j]}  rollout {k}')
print('step  dt_ms send |  a5     des    goal   ref_q   ref_v |  sent  |   q      qd    dq/dt | dist  speed')
for i in range(150, 215):
    dt_ms = (lt_[i]-lt_[i-1])*1e3
    fd = (q[i+1,j]-q[i,j])/(lt_[i+1]-lt_[i]) if i+1 < n else np.nan
    print(f'{i:4d} {dt_ms:5.1f}  {"S" if newsend[i] else " "}   | {T["actions"][k,i,j]:5.2f} {des[i,j]:6.3f} {rgoal[i,j]:6.3f} {refq[i,j]:6.3f} {refv[i,j]:6.2f} | {sent[i,j]:6.3f} | {q[i,j]:6.3f} {qd_[i,j]:6.2f} {fd:6.2f} | {dT[k,i]:.3f} {vT[k,i]:.3f}')
```