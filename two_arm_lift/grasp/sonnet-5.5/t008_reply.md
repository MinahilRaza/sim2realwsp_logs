HYPOTHESIS: Robot0's gripper fingers move at about half speed in the target environment, independent of the command magnitude; whether the grip is also weaker (a lower force limit) is still open.

The gripper only responds to the sign of its command: in training, opening speed is about 0.0036 m/step for every command magnitude above 0.25, for both robots. In the target, robot0 opens at a flat 0.0019-0.0020 m/step for all magnitudes, while robot1 is unchanged. Scaling up the gripper output row therefore cannot speed the fingers up. Any fix has to change when or how consistently the policy commands close and open, and how it interprets the slower finger state. Next I need to see how the failures happen after the lift: does the pot slip out of robot0's fingers while it commands close (a weaker grip), or does the policy command open (a7 < 0) and release it? I will print a time course for the failures that lifted and then dropped (73, 56, 79, 72), showing:
- pot height and the grasp flags;
- both gripper commands and finger positions;
- the vertical offset between each gripper and its handle.

```python
def trace(i, ts):
    s=seeds[i]; O=tg['obs'][i]; A=tg['actions'][i]; P=tg['phases'][i]
    print('seed',s)
    for t in ts:
        print(f' t{t:3d} potz {O[t,2]-0.8:.3f} g0={int(P[t,2])} g1={int(P[t,3])} lift={int(P[t,4])} | a7 {A[t,7]:+.2f} q0 {O[t,65]-O[t,66]:.3f} rel0 {O[t,13:16]} | a15 {A[t,15]:+.2f} q1 {O[t,115]-O[t,116]:.3f} rel1 {O[t,16:19]}')
for i in [18,14]:
    trace(i, list(range(40,160,6)))
```