HYPOTHESIS: The weaker target fingers are pinned by the lever under the policy's advance push. The policy cannot back off because it reads gripper aperture only from finger 2 (target-only deep jams). In hold, the lever forces a one-sided grip that the policy reads as "closed", so it pulls less (ep1 sag).

The turn phase is unaffected by the weaker gripper: the median 0.2 → 1.4 rad turn takes 75 steps in training and 74 in the target. A1's 2-16% lower turn effort (mean about 6%) would cost only about 5 steps, against openings that typically occur at t170-240 out of 500. The A1 edit was recomputed from the original weights and saved in run 65, and it is identical to /work/best_1. The evidence chain is complete. Deep jams are target-specific (0/100 training episodes, 3-5/20 target). They stall when the advance push is high, and A1 moves those pushes into the regime where the recorded target escapes happened. The hold misreading is corrected (ep1 pull 22 → 46). The remaining shallow-jam failure is pre-existing (all 6 training failures) and is unchanged by A1. I will finish the notebook with the decision, the alternatives and the save run, and keep a copy of the final edit. There is nothing left to confirm or refute here; this run documents the result.

```python
import shutil
os.makedirs('/work/best_final', exist_ok=True)
for n in ['W0','b0']: shutil.copy(f'/work/edited/{n}.npy', f'/work/best_final/{n}.npy')
notes_final = """
## Session 2 conclusions (runs 53-65)
- Failure classification: ALL 6 train failures (ep9,11,34,49,56,78) = shallow jam (fingers fully open, lever beside f1, loc_y .031-.040,
  d~4cm) -> pre-existing policy weakness; target ep14 same type. Deep jams (>=20 steps f1<25mm while f2 open) train 0/100, target 3/20
  (ep5,7,9; short in ep6,16) -> target-specific. ep1 = hold sag (target-specific).
- Within-z-bin data: target f1 stalls when z push <= -3 (any lat) or lat>30; opens at z>-3 (1.45-2.5 mm/step). A1 deep-jam pushes
  ep7[-27,-26,+19] ep5[-22,+21,-1] ep16[-24,+10,+2] ep9[-29,-38,+22] = same regime as recorded escapes (ep7 t88, ep16 t50).
- kNN quasi-static finger model: too noisy (mis-predicts orig ep9) -> not used as evidence.
- C (lateral output x0.7, min-norm on W2/b2): alone deep stalls 128/342 (A1: 18), hold worse (31.5); C' (pure local-y oblique) made
  ep5 lateral +46 because jam actions are saturated pre-clip -> output-side edits fragile; rejected. A1+C not adopted (global changes).
- Per-unit decomposition: jam relief and grasp side effect carried by same units (corr -0.53), distributed -> unit-selective remap pointless.
- A1 side effect: grasp stage (f1 >=5mm more open; 292 train/64 target states): lateral +1 -> +13, z +11 -> +6, close 47%->67%.
  Data: lat push re-centres (d(asym)/d(lat) -0.07 train, -0.16 target per 10mm, p<0.05) -> benign/helpful vs one-sided grip.
- A1 approach changes: train mean|dlat| per ep median 1.8mm; clean target eps 0.7-5.3; deep-jam eps 12-35.
- Turn durations train 75 / target 74 steps (median); A1 turn effort -6% (~5 steps), negligible.
## FINAL: A1 (alpha=1) recomputed from original and saved in RUN 65 (== /work/best_1 == /work/best_final).
  Predicted target: orig 17/20; A1 should remove deep-jam and hold-sag failures; shallow jams (~5-6%) remain -> expect ~88-93%.
  Train expected ~unchanged (~94%): A1 neutral where q1=-q2; train failures are shallow jams where A1 is neutral.
"""
with open('/work/notes.md','a') as f: f.write(notes_final)
print(os.listdir('/work/best_final'), '| edited:', edited())
```