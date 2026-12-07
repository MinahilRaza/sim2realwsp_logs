HYPOTHESIS: The target carton is about 3.7 cm shorter, with its centre 1.85 cm lower. The policy closes its gripper at the absolute hand height it learned for the 16 cm carton, which is at or above the short carton's top, so it grasps air or tips the carton.

The mechanism check supports the arm pathway. Over the carton, the edited policy commands more descent on recorded frames: −20.1 vs −18.4 mm per step in target frames 0-2 cm below the top, and −11.2 vs −9.0 mm in train frames more than 2 cm above it. The close command itself is almost unchanged, so the hand is lower when the policy's velocity-timed close happens.

The gain survives perturbation. Across two sets of perturbed initial states (extra 0.02 rad joint noise, carton xy ±3 cm), the shallow or above-top close fraction drops from 0.65-0.71 to 0.27-0.30, and P^ rises from 0.61-0.67 to 0.74-0.76, with the geometric 3.7 cm shift in between. Taken together with the release checks, F2 at 5.0 cm is my submitted edit. I will now write the findings and the decision into the notes so the record is complete.

```python
notes = open('/work/notes.md').read()
notes += """
## Runs 81-100 (after restart)
- Run-80 numbers (0.94 'mean-direction') NOT reproducible; correct numbers for constant remap F2(dzh=.037,dzm=.0185): target good .62/above .17 (base .34/.48), train .97. Transform remap_meandir == weight edit build_F2 (max |da| 1e-6).
- Seed-selection logic: seeds 0-12 = 10S+3F, then only F collected (15,24,25,35,37,39,40) -> base TARGET success ~31/41 = ~75%.
- Recorded first-close depth vs success (target): above top 4/8 S (regrasp), 0-2cm below top 0/6, >=2cm 5/5. All 10 target failures are grasp failures.
- Calibrated predictor P^ (target table: <0:.75, 0-1.5:.05, 1.5-2:.4, 2-7:.95, >7:.85) on 100 transplanted init states:
  base .64 | F2 .037 .68 | .042 .74 | .046 .78 | .050 .79 | .055 .80 | .065 .85 | .075 .89 ; train-geom P^ .78-.81 for all.
- Transmission of perceived shift to actual close depth only ~0.6-0.75 (close timing velocity-driven). dzh=.050 gives realised +3.6cm (= top drop 3.7) and restores training depth distribution (median 3.7 vs 3.2cm, shallow<2cm .22 vs .25).
- s (milk z) must stay at measured .0185 (s=dzh/2 -> P^ .70).
- F1 grip bias: -0.6 P^ .77 but release >5 early 9% train, over-compartment .95->.80; -1.0 P^ .81, early 26%, over .62. F2+F1(-0.4): P^ .84 but over .71. => rejected.
- F2 .050 release check: >5 early 2% train/0% target; over-compartment train .95->.89, target .83->.83. Frame |da| joints ~.12 all phases; grip sign flips 6% pregrasp, 4% held.
- Frame-level: close command prob nearly unchanged; edit commands more descent (target 0-2cm below top: -20.1 vs -18.4 mm/step).
- Perturbed init (joint noise .02, carton xy +-3cm), 2 reps: base P^ .61/.67 -> F2.050 .74/.76 (shallow .71/.65 -> .30/.27).
- Carry clearance train p5 7.8cm; F2 .050 est. ~0.7cm lower.
## CURRENT BEST (saved run 98, copy in /work/best_1): F2 build_F2(W_orig, dq=dq_mn.mean(0)*5.0, dzh=0.050, dzm=0.0185); only W0,b0 changed.
"""
open('/work/notes.md','w').write(notes); print(len(notes))
```