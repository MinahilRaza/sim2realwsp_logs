HYPOTHESIS: The policy uses robot0's finger velocity as its "still closing, do not lift" signal; in the target environment robot0's gripper slews at half rate, so the signal is half as strong, robot0's arm lifts before the fingers have clamped handle0, giving a missed or misplaced grip that later slips or forces a slow re-grasp.

Seed 65 repeats the pattern exactly: in training the fingers are on the handle by step 50 (gap 22.5 mm) and the lift command turns on at 52; in target the lift command is already +16 to +28 at steps 48-50 with the close command at -0.2…0 (gap 56-49 mm), the hand rises 9 cm away from the handle, the fingers close on air (gap 2.6 mm) and robot0 has to re-open and retry. So the early-lift mechanism accounts for seeds 56, 65, 72, 73, 79. I will check the last flipped case (seed 53) and write my notes file now, since the diagnosis is settled enough to record. After that I will define the candidate edits and offline tests.

```python
notes = """# NOTES (pot lift, target env repair)
## Diagnosis (runs 1-19)
- Target env difference: robot0's gripper set-point slews at HALF rate. Finger model (set-point c += speed*sign(a7), kp1000, damp100, F20)
  fits train r0/r1 and target r1 with speed 0.2 (rmse 0.04-0.08 mm); target r0 only with speed 0.1 (0.034 mm; 0.2 -> 3.8 mm). Arms, robot1 gripper unchanged.
  Finger closing velocity: train ~0.064 m/s, target r0 ~0.034 m/s.
- Failure mechanism: lift of robot0 arm starts before fingers clamp handle0. Train: c0 at eef-rise = 1.0 in 20/20 twins; target: 0.1-0.9 in many.
  Missed/misplaced grasp (seeds 56,65,72,73,79) -> re-open/regrasp or slip -> drop. Seeds 11,14,68 fail in train too; 28 is hard in both.
- Localization: group patching (96 train eps): robot0_gripper_qvel waiting->lifting obs changes lift0 by -18.3 mm/step (robot0_joint_vel -17.5, gripper_qpos -3.9, rest <1).
  Lift measure: lift0 = 0.05*Jz0.a[0:7] (Jz fitted from data, R2 0.98).
- Synthetic frozen-arm slow-close test (20 target 'hand arrived' states): train-rate fingers orig: lift0 -4 during closing, +22 after stop.
  target-rate fingers orig: +6..+12 (65-85% >5) => premature lift. qvel0 x2: -7..-3 (10-25%). x3: -16.
- Pathway distributed over many h0 units (top unit -1.5 of -14.9; additive) => edit input columns W0[:,67:69], not single units.
## Candidate edits
- A: W0[:,67:69] *= 2 (+ b0 compensation for mean) : read finger velocity in training units. (primary)
- B: b2[7] shift to close earlier (anticipation) : to compare.
"""
open('/work/notes.md','w').write(notes)
timeline2(13, 20, 100, 3)   # seed 53
```