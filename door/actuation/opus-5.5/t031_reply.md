HYPOTHESIS: The 2-step action latency and the softer servo (kp 50→25, kd 14→10) change the closed-loop dynamics of the policy's joint feedback. Fast modes become lightly damped (|λ| 0.79→0.90, period ~9) and slow posture modes ~20% slower, so the arm drifts along its redundant directions during approach and turn. At the latch the policy then reads an unfamiliar arm configuration and stops pushing the lever.

The slow-mode analysis favours the input-side fix. Reading joint velocity and acceleration at half strength (F1) restores both the fast damping (0.79 vs 0.79 in training) and the slow posture time constants (turn 65/47/17/11/8 steps vs 65/46/17/10/6 in training; reach 98/62/30/10/6 vs 96/64/35/11/5). The original target is ~20% slower (79/56/20/12/9). There is a simple physical reason: for overdamped posture modes the time constant ∝ (servo kd + policy velocity gain)/(policy position gain). With kp halved (kd/kp 0.28 → 0.40), roughly halving the policy's velocity gain restores that ratio, and it also restores phase margin for the latency. Output-gain variants make the posture modes faster than training and cost damping, and the drift that kills the failures is in the null space, where task-space load (which output gain would address) plays no role. Next I'll check how sensitive the match is to α (0.35–0.7). I'll also check a side effect: the gripper output reads the same velocity inputs, so I'll measure gripper-command sign agreement and mean between original and F1 on training states per phase.

```python
for av in [0.35,0.4,0.5,0.6,0.7,1.0]:
    e1=closed_loop_eigs3(Kq,Kv,Ka,25,10,2,[1]*7,av,av); e2=closed_loop_eigs3(Kq_r,Kv_r,Ka_r,25,10,2,[1]*7,av,av)
    s1=summarize2(e1); s2=summarize2(e2)
    print(f'alpha {av}: turn fast {s1["fast_med"]}/{s1["fast_p90"]} slow {slow_tc(e1)} | reach fast {s2["fast_med"]}/{s2["fast_p90"]} slow {slow_tc(e2)}')
print('TRAIN ref: turn fast 0.787/1.024 slow [64.6 45.9 17.4 9.7 5.8] | reach fast 0.745/0.905 slow [95.9 64 34.5 10.7 4.5]')
# gripper side effect on training states
def grip_check(Wa,Wb,D,eps):
    O=D['obs'][eps]; pmk=phase_mask(O); X=O.reshape(-1,64)
    ga=np.clip(policy_forward(Wa,X)[5][:,7],-1,1).reshape(O.shape[0],-1); gb=np.clip(policy_forward(Wb,X)[5][:,7],-1,1).reshape(O.shape[0],-1)
    return {k:(round(float((np.sign(ga[v])==np.sign(gb[v])).mean()),3), round(float(ga[v].mean()),3), round(float(gb[v].mean()),3)) for k,v in pmk.items()}
print('gripper (sign agreement, mean orig, mean F1) train:',grip_check(Worig,WF1,tr,okeps))
print('gripper target:',grip_check(Worig,WF1,tg,list(range(20))))
```