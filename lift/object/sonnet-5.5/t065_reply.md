HYPOTHESIS: The target cube is physically larger (about +3.5 mm half-size) and heavier (about +0.04 kg). The extra weight makes the hold sag, and the policy has no integral action, so I correct this with a weight feed-forward gated by the policy's own hold detector. The larger size removes lateral finger clearance and causes some stalls, which I could not fix safely offline.

The final edit is saved and copied to /work/best_2: E1 (exact input shift) and E2 (payload feed-forward on unit 125, at 1.75× the physical weight difference). I now record the findings, the edits and the offline checks in the notes, and verify the tensor names, shapes and dtypes against the originals, so the submission is consistent.

```python
notes_add = """
## UPDATE (runs 41-64) -- FINAL STATE = /work/best_2 (also /work/edited)
- Target failures (3/20): ep2 = stall (fingertips on cube top, y_cross 15.7mm vs reduced clearance), ep10 and ep15 = hold too low
  (cube z 0.837, held at diagonal/wide grip fw 0.055-0.069, cube 6-10 mm below grip site). Train failures (9/100) are mostly missed grasps
  (x overshoot ~1cm or stall), not hold failures.
- Hold phase: commanded z (FK Jacobian, 20Hz) train -0.70 mm/step vs target +3.95 -> delta_w = 4.64 mm/step; hold eef z 8.95 mm lower in target
  (0.8549 vs 0.8639) => empirical k = 0.52 mm/step per mm. Equilibrium argument: adding delta_w restores the train hold state independent of k.
- Panda FK (DH params remembered, base/tool calibrated, rms 0.05 mm vs eef_pos) used for Jacobians: commanded dz = 0.05*J*a. Realised/commanded:
  x,z 0.16-0.17; y only 0.03 (y is realised through heavy joints 0/2 whose commands partly cancel; joints 1,3 saturated in approach).
- Lateral y gain is weak (0.018/step closed-loop). Scaling the g2c-y input (m=1.5..3) raises y gain but changes joint 2 action by ~0.6, a_grip +0.07..0.25
  in approach with sign flips (up to 7% late-approach steps) => REJECTED. y-offset shift also rejected (constant lateral bias in hold, no verification).
- Gate unit 125 (layer 1) is the best hold detector by far (margin 0.95 vs 0.28 for next). In target hold it dips (pre 2.3 vs 3.3 in train; p5 0.95):
  diffuse causes (finger width reading, cube z/x, wrist angle), no single input to calibrate. Design margin covers it.
- E1 alone: tiny (dCz -0.03..-0.19 mm/step, dCy +0.3..0.9 commanded, a_grip -0.03 in hold, no sustained runs <=0). Kept as calibration of cube size.
- E2 timing: add becomes >3 mm/step only ~4 steps after first sustained close, when policy's own Cz already turns upward (-3.5 -> +13). Safe.
- E2 final = 1.75x physical weight difference (7/6 of earlier 1.5x): compensates gate dips in wide-grip eps (1,10,15 add 3.4-4.3 vs 4.8).
  Hold mean add 5.6 mm/step (target and train). Predicted target hold eef z 0.862-0.866 (train hold median 0.863, p95 0.873).
- Offline prediction (last-step cube z + add/k, k 0.35-0.8): 19/19 non-stall target episodes above 0.84, incl. ep10/15 (0.843-0.847 at 1.75x).
  Frac of last-100 steps above thr: 0.869 -> ~0.98-0.99. Remaining expected loss: stalls (ep2 type, ~5-10% of episodes, ~half recover).
- Expected target success ~ 88-92% (train env ~91%). SE 2-3 pp.
- Edit file contents: b0 (E1 exact input shift obs2,obs9 by -3.5 mm), W2[:,125] and b2 (joint rows 1..5 only, gripper row untouched).
- Code runs: E1 saved earlier (run <=40), final E2 scale 7/6 saved in run 64 (built from /work/best_1).
"""
with open('/work/notes.md','a') as f: f.write(notes_add)
for n in NAMES:
    a=load(n); o=load_original(n)
    assert a.shape==o.shape and a.dtype==o.dtype, n
    assert np.isfinite(a).all()
print('shapes/dtypes ok; edited tensors:',edited())
print('notes length',len(open('/work/notes.md').read()))
```