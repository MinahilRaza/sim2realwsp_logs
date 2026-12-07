HYPOTHESIS: The target arm servo is delayed by 2 steps and about half as stiff. The policy reads the smaller joint velocities as "arrived", so the gripper closes early, and the delayed feedback makes the gripper oscillate. The fingers therefore reach the carton top too narrow (target arrivals with opening below 60 mm: 8/20 recorded, against 2/20 in training).

The arrival probe reproduces both environments with the original policy. In the training plant it gives 3/20 arrivals narrower than 60 mm at a median step of 65 (recorded 2/20 at step 61). In the target plant it gives 9/20 at a median step of 89.5 (recorded 8/20 at 95.5), and the median lateral offset grows from 1.9 to 3.1 cm. This second validation, now at the decisive moment, makes the probe a credible offline test bed for edits. I'll now run the arrival probe for the candidates in both plants: A (vel ×1.4), A2 (vel ×1.4 and acc ×1.6), B (joint outputs ×2) and C (A + B). If A or A2 brings the target-plant count of narrow arrivals from 9 down toward 2-3 and the lateral offset toward about 2 cm, without a large delay in arrival and without worse training-plant numbers, the velocity-reading calibration is confirmed as the main repair for the approach.

```python
summ = {}
for nm in ['orig', 'A: vel x1.4', 'A2: vel x1.4, acc x1.6', 'B: joint out x2', 'C: A + B']:
    r1, s1 = arrival_summary(cands[nm], 'tg'); r2, s2 = arrival_summary(cands[nm], 'tr')
    summ[nm] = (r1, r2)
    print(f'{nm:24s} TARGET {s1}')
    print(f'{"":24s} TRAIN  {s2}')
```