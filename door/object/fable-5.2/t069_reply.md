HYPOTHESIS: In the target environment the handle lever is about 45 mm shorter (tip ends ~20 mm before the handle site instead of 25 mm beyond it), so the policy, which aims its palm and fingers at the handle site, only catches the lever tip, slips off at about 0.8-1.0 rad of handle turn, and the latch never releases.

The V4 edit is saved (W0 and b0 only; the other tensors are untouched), the reloaded weights reproduce the in-memory actions exactly, and a single-precision forward pass differs by 2e-6, so numerical precision is not an issue despite individual W0 entries growing from 0.4 to 6.8 in the door and handle position columns. Before doing more checks I will write the findings of runs 41-68 into the notes file, so that nothing is lost if the conversation restarts: how V4 is built, the comparison numbers against the alternative fixes, the geometric predictions, and the list of checks still open. This run only writes the notes and prints them back for verification.

```python
notes_add = r"""

## Runs 41-68 (after restart): candidate chosen and SAVED (best_1 = /work/edited = V4)
- Latch release angle is the same in both envs (door passes 0.05 rad at q=1.13). Target failures = handle stalls 0.75-1.08 then springs back.
- Train successes: door-side finger (f1) passes AROUND lever tip (centre 40.6+-3.3 mm rel site, inner-edge clearance to tip min 1.0 / 5% 1.8 / med 6.0 mm),
  then sits behind lever in early turn: overlap with lever min 14.8 / 5% 23.6 / med 34.3 mm, finger 20.7 mm behind lever centre plane.
  Target: NO episode gets the finger behind the lever (overlap -0.5..-21 mm) -> even the 2 successes are tip presses.
- Force is not limiting: train turn rate ~ r^-1.6 (faster at small radius), rate constant in q; joint loads change <=0.03 action units when spring torque rises 80%.
- EDIT (kind: input-side re-referencing, rank-3 update of W0 plus b0; network computes original policy on a VIRTUAL observation):
  obs' = obs + G (L4 obs + c4);  W0' = W0 (I + M), M = (G/sig) L4 sig ; b0' = b0 + W0 (G/sig)(L4 mu + c4).
  L4,c4: Delta = 0.36*[(door_pos - handle_pos) + c_est(yaw,hinge)] = -45 mm * lever direction (error <=1 mm approach, <=4.5 turn, <=8 hold; kappa=1).
  G = G_from_A(A_v4,Qxy4,Qz4): handle_to_eef += Delta, door_to_eef += Delta, eef_pos -= Delta, joint_pos -= A Delta (+ cos/sin linearised at Q).
  A_v4 (7x3) = average of exact orientation-preserving inverse Jacobians evaluated at MIDPOINT configs (hab <-> 45 mm displaced), all successful
  train states (every 4th) with d<0.10; xy columns weighted cos^2(handle q), z column sin^2(handle q). (V1 = same without midpoint/near; V3 midpoint only; V5/V6 other z weights.)
- Self-consistency (true hand pose when net sees habitual state), V4: approach along -44 / normal +2..3 / up +5 mm; early turn -41.6/-1.3/+1.0;
  turn -38/-5/0; release -43; pull -47; hold -45; cmd mismatch 2.6-3.9 mm/step; grip diff <=0.1; hand rotation <=1 deg.
- Predicted target geometry (train trajectories mapped), tip -20: crossing clearance 1.1/2.0/5.6 (train 1.0/1.8/6.0); overlap 7.5/16.4/27.1 (train 14.8/23.6/34.3). tip -18: clearance -0.9/0/3.6.
- Start transient: translation-driven initial offset is forgotten by t=30 (slope 1.0 -> 0.32 @t20 -> 0.01 @t30); hook depth depends on door yaw (-56 mm/rad), not on start offset.
- Alternatives at truly displaced states (cmd mismatch mm/step, grip err, attractor shift): T1 handle-relabel 15-20, 0.4-0.8, -32..-72; S1 steering b1 10-18, 0.4-1.4, -33..-75;
  B2 output bias 8-17, 0.3-1.5, -24..-66/nan; V-family 5-7 (approach), <=0.15, -43..-47.
- Palm vs assumed handle-base cylinder (r 25 mm, remembered geometry, unverified): at 45 mm shift clearance 5% -1.6 mm / median +2 in hold; 38 mm: >=3 mm. Fingers never close.
- Target recorded states: V4 commands inward along lever in all phases (-11..-29 mm/step vs ~0 orig).
- Training env expectation: finger would hit the long lever front face (clearance about -38 mm) -> training success expected to drop strongly (inherent: lever length is not observable).
- Identity edited(obs)==orig(virtual obs) 5e-14; float32 diff 2e-6. Saved in run 68.
- Open: optional hinge-linear correction for turn accuracy (small gain), final write-up.
"""
with open('/work/notes.md', 'a') as f:
    f.write(notes_add)
print(open('/work/notes.md').read()[-3800:])
```