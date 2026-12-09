HYPOTHESIS: unknown. The target rollouts mostly do reach SUCCESS, but far too late (61-420 s instead of under 60 s), and several reach at_goal long before SUCCESS. Suspected causes are slower motion, oscillation near the goal or a command-path limitation.

In the training environment the same 16 starts and goals give 11/16 SUCCESS. In the target, 15/16 eventually succeed, but only 3 within 60 s. Some reach at_goal much earlier than SUCCESS: r181051_02 is at_goal at step 4127 but succeeds at step 14101. So the policy moves the box towards the goal but slowly, and it has trouble holding the box at the goal. I will now read a terminal log (status lines, warnings, summary) and the header of the CSV files, to look for clues such as the velocity limit, arm lock, timing or warnings. If the logs show a velocity cap or latency, that points to a command-path difference rather than box physics.

```python
stem = '20261202_181051_02_goal_x+0.139_y+0.185_yaw+59.3'
txt = open(f'/data/robot_logs/terminal_{stem}.log').read()
print(len(txt.splitlines()))
lines = txt.splitlines()
print('\n'.join(lines[:60]))
print('....')
print('\n'.join(lines[-40:]))
```