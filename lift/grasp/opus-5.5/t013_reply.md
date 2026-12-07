HYPOTHESIS: The target cube is heavier, so a grasp that lifts a light cube in training lets the heavy one rotate/slip out (ep 15), stall against the table (ep 16) or stay below 0.84 m (ep 6). The policy's lifting effort and payload compensation are calibrated for the light cube.

Ep 15 shows the mechanism clearly. Training and target grasp the same way, but in the target the cube tilts progressively (5°→90°) while the arm lifts; the fingers squeeze past it (width 0.022→0.001) and the cube falls. In training the same edge grasp holds at 9° tilt. Ep 16 target ends up in a stalled configuration: the gripper presses on a 31°-tilted cube resting against the table, with constant actions and zero motion, and never makes a clean grasp. Next I will examine ep 6 (grasped but stuck low) and the late-lifting ep 18 over a longer window. The question is whether the arm attempts to lift and fails under the load (strength problem) or whether the policy itself stops commanding lift. A large sustained lifting command with no rise would point to insufficient effort. Small commands at a low height would point to the policy's internal height reference/feedback being miscalibrated.

```python
for i,rng in [(6,range(92,240,6)),(18,range(380,440,4))]:
    print('EP',i,'TARGET'); ts(i, rng, Otg,Atg,Rtg)
print('EP 6 TRAIN'); ts(6, range(92,140,6), Otr,Atr,Rtr)
```