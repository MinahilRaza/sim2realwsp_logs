HYPOTHESIS: In the target, the coordination between the two arms breaks. Robot1 closes its gripper on nothing (opening around 0.001–0.005 m) and then stays about 8 cm from its handle for the rest of the episode. Either robot1 cannot move where the policy commands, or the policy stops commanding it there. The cause (arm dynamics or the pot moving) is not yet clear.

The timelines show two patterns. In target episode 7, robot0 alone raises and tilts the pot (tilt 8.6° at step 40, before robot1 grasps). Robot1's gripper then closes fully on nothing (g1q 0.003), and the pot later slides and tilts to 50°. In target episode 9 the pot stays flat on the table from step 120 onward. Robot0 holds its handle, but robot1 hovers at d1 ≈ 0.08 m with its gripper mostly open and never re-approaches. In training, robot1 settles at d1 ≈ 0.02 m. To tell "robot1 can't move" apart from "the policy doesn't ask it to move", I'll look at the steady-state (steps 150–500) robot1 actions and joint velocities in target episode 9. Large saturated actions with near-zero joint motion would indicate an actuation problem in the target (weaker gain, friction, or a load). Small or oscillating actions would indicate that the policy's internal state has settled on a wrong fixed point.

```python
o=tg['obs'][9]; a=tg['actions'][9]
np.set_printoptions(precision=3, suppress=True, linewidth=150)
print('robot1 actions mean 150-500', a[150:500,8:16].mean(0), 'std', a[150:500,8:16].std(0))
print('robot0 actions mean 150-500', a[150:500,0:8].mean(0))
print('robot1 jvel mean', o[150:500,90:97].mean(0), 'abs', np.abs(o[150:500,90:97]).mean(0))
print('robot1 q at 150, 300, 499', o[150,69:76], o[300,69:76], o[499,69:76])
print('g1 to h1 at 150,300,499', o[150,16:19], o[300,16:19], o[499,16:19])
# compare train ep9 steady state
o2=tr['obs'][9]; a2=tr['actions'][9]
print('TRAIN robot1 actions mean 150-500', a2[150:500,8:16].mean(0))
print('TRAIN g1 to h1', o2[300,16:19], 'g0 to h0', o2[300,13:16])
print('target g0 to h0', o[300,13:16])
```