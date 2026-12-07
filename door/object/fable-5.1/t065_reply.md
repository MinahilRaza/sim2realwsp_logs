HYPOTHESIS: The target handle resists turning and springs back when released; its reaction shoves the compliant eef toward the robot while the fingers — which in training cage the lever between them — drift shut because a7 is sign-neutral in contact, so the lever escapes the finger gap, the eef slides off, the handle springs back and the door stays shut; half-closed fingers additionally attenuate the learned push.

H4 (W2[7,79] += 0.8, W2[7,65] += 0.3, b2[7] −= 1.1) does what was intended: a7 is unchanged far from the handle (>10 cm: +0.22…+0.38 as before) and once the door is open (+0.63 vs +0.65), while within 6 cm with the door closed it becomes reliably "open" in the target (p(a7<0) 0.87–0.93 vs 0.45–0.50 originally) and in training (0.95–0.98 vs 0.44–0.81, where the lever held the fingers open anyway); arm outputs are untouched. From the finger-closing rate observed in the target (≈2 mm/step per unit sign imbalance) this re-opens half-closed fingers within ~10–15 steps, and the original arm pathway then produces a push of ≈1.0–1.06 instead of 0.47–0.55 on target near states (the regime in which the 4 target episodes that turned the handle fully operated). I save H4 as the current best, keep a copy, and write the notebook; next I will examine whether a complementary edit for the eef's forward drift is warranted.

```python
import json
edH=make_H(0.8,0.3)
save_edit('W2',edH['W2']); save_edit('b2',edH['b2'])
print('edited:', edited())
os.makedirs('/work/best_1',exist_ok=True)
for f in os.listdir('/work/edited'): shutil.copy(os.path.join('/work/edited',f),'/work/best_1/')
notes = """# NOTES (door task, target env repair)

## Diagnosis (runs 41-63)
- Train success 94/100; target 2/20 (eps 1,19). Initial states identical; obs diverge at first lever contact (joint_acc).
- Target handle is HARD TO TURN: no free wobble (train handle swings to -0.15 rad on light touches, target stays at -0.002),
  starts 3-9 steps after contact, springs back at ~0.25 rad/s when released (ep0: 1.55 -> 1.15). Lever geometry identical
  (handle z vs angle), latch releases at handle 1.26-1.52 rad in both envs. Door hinge speed normal in target ep19.
- Failure: handle stalls at 0.75-1.1 rad in 16/20. Eef slides off the lever: handle_to_eef y drifts -0.02 -> -0.045 (eef toward robot),
  z +0.01 -> +0.03 (eef below lever). Drift is caused by pushing against the resisting lever (corr(push, ddy) = -0.59 in target; ~0 drift in train).
- Gripper geometry: fingers point down, close along world y (door-robot axis). In training the lever sits between the fingers
  (dy=-0.019, door-side finger pad at -0.035) and holds them open at 0.040 even though a7 is sign-neutral (p(a7>0)=0.5) in contact.
  In target the fingers close (0.031 -> 0.009 in ep2; 0.000 in ep0) because the gripper integrates sign(a7) and nothing blocks them,
  the lever escapes the finger gap and the eef slips off. Target successes vs failures: push 1.1 vs 0.45, dy -0.018 vs -0.030, dz 0.009 vs 0.028.
- Policy push (projection of joint action on mean turn-phase action dir) in turn phase: train 1.58, target 0.47. Counterfactual group
  swaps on target turn states: fingers set to training values -> 0.91; + eef-lever offsets -> 1.26; + vel/quat/jpos -> 1.49.
  => finger state is a spurious phase cue (closed fingers = approach = don't push). Output gain scaling cannot fix it (x3 -> 0.74).
- a7 pathway: near handle (d<6 cm) train a7 mean -0.12, target +0.06. Unit h1[79] = +1 far & door open, -0.3..-0.7 in contact w/ door closed,
  same in both envs, original W2[7,79]=+0.07 (existing 'open at handle' pathway). Unit 65 similar but weaker.

## Edits tried
- E1 perceive fingers as open (fold W0 cols 60,61 into b0): push 0.47->1.06 but reach-phase arm actions change 0.35 and a7 -> close everywhere. Rejected.
- Earlier (runs <40): W2[7,186] -0.5 / +W2[7,92] -0.3: p(a7<0) near only ~0.65-0.7, adds closing bias at 3-8 cm. Weak.
- G1-G3 (units 186,139,255,100): units weak in target near states (0.1-0.2) -> p(a7<0) only 0.66. Rejected.
- H4 (CURRENT BEST, run 64): W2[7,79]+=0.8, W2[7,65]+=0.3, b2[7]-=1.1. a7 unchanged far (>10cm) and when door open;
  near handle door closed: target p(a7<0) 0.87-0.93 (was 0.45-0.50), train 0.95-0.98. Arm outputs untouched.
  Predicted: fingers reopen in ~10-15 steps, lever stays caged, push restored to ~1.0 (original arm pathway with open fingers).
  Copy in /work/best_1.

## Open questions / next
- Complementary edit for forward drift (eef pushed toward robot)? Policy reacts to dy perturbation -0.01 with eef motion toward door & up (weak).
"""
open('/work/notes.md','w').write(notes); print(notes[-600:])
```