HYPOTHESIS: The target cube is about 3x heavier, so the arm sags under load in holds, and the cube is not pushed to the finger centre during grasping, leaving an off-centre clamp whose sideways-error reading (g2c_y, finger asymmetry) and tilt reading drive the hand down or freeze it.

FINAL ANSWER

I could not run episodes, so every effect below is a prediction from forward passes on recorded observations, not a measured success rate.

**DIAGNOSIS**

The target cube is roughly three times heavier than the training cube; nothing else about the environment appears to differ. The policy fails there through three mechanisms:

1. **Off-centre clamp (stall or jam).** The policy descends with a deliberate sideways offset and relies on the closing finger to push the cube to the centre. The heavy cube does not move, so the hand clamps it about 10 mm off-centre, sometimes tilted with an edge on the table. The policy reads that offset (`gripper_to_cube_pos` y, and finger positions it never saw asymmetric in training) as a sideways reach error. Its joint-1 response to that error presses the hand down, so the cube stays at 24-31 mm (ep6, ep16, and ep18 until step 400).
2. **Low holds.** The extra weight alone lowers the hold by about 2 mm. A cube left slightly off-centre between the fingers lowers the hand further, about 1.3 mm per mm of finger asymmetry. Two recorded successes ended only 3-4 mm above the success height (ep1 at 43 mm, ep2 at 44 mm).
3. **Frozen arm over a tipped cube.** If the cube is knocked over by 90 degrees, the tilt reading parks the policy at a dead fixed point with the gripper closed above the cube (ep15). The same state accounts for 7 of the 9 training failures.

**EVIDENCE**

- **Heavier cube.** A response model fitted on training holds (R² about 1) leaves a consistent residual in every target hold: joint 1 +0.126 mrad/step, joint 3 -0.065, joint 5 -0.056, against a training spread of 0.004-0.007. The free-space residual is zero. The vertical drive the policy must supply to hold still is 0.057 in target against 0.023 in training, which gives a mass ratio of about 3.
- **Stall and jam.** Fingers sit at 15 and 34-40 mm from centre and the sideways offset reads +10 mm. Setting that reading to zero raises the vertical drive by +0.13 (ep6), +0.17 (ep16) and +0.10 (ep18). Training fingers are symmetric to 0.7 mm; stalls and jams show about 10 mm.
- **Holds.** Shifting the same grasp vertically (kinematics accurate to 0.09 mm) shows the load alone costs about 2 mm, yet ep1 and ep2 sit 10-12 mm below their training twins. Target holds have a mean finger midpoint of -1.4 mm, and -3 to -4 mm in the low ones.
- **Frozen state.** With the tilt reading removed, the policy on a tipped cube matches the original on an upright cube (action difference 0.04-0.06). The commanded hand motion goes from 0.02 to 2.3 mm/step, upwards, and the gripper command flips from +0.55 to -0.65 (re-open).
- **Baseline.** Recorded success is 17/20 in target (failures ep6, ep15, ep16) and 91/100 in training.

**FIX**

I changed W0, b0, W2 and b2; W1 and b1 are untouched. Three of the four parts change what the policy reads from its inputs; the fourth is a small hand-set offset.

- **G1 (sideways reading).** The finger columns of W0 (obs 56, 57) gain half of the g2c_y column, rescaled, with a matching b0 term. Every first-layer unit now reads the cube's offset relative to the finger midpoint, which is zero for a clamped cube wherever it sits.
- **S1 (finger reading).** The finger columns read only the half-opening, not each finger separately. With G1 this makes the first layer invariant to sliding the cube and fingers together along the finger axis (checked to 2e-7; the original changed actions by up to 1.6 per 10 mm).
- **E1 (tilt reading).** The W0 columns for cube quaternion x and y (obs 3, 4) are zeroed, with b0 keeping the upright-cube constant. A cube tipped onto another face is treated as the upright cube it geometrically is.
- **F2 (load feed-forward).** An offset of a1 -0.050, a3 +0.026, a5 +0.023, equal to the measured extra load. It is routed through the policy's own "hand closed" unit 125 (+0.99 closed, -0.999 in approach) via W2[:,125] and b2, so it vanishes during approach.

Alternatives compared (also in `/work/alternatives.csv`):

| Fix | Stall drive (ep6) | Stall settles at | Jam drive ep16 / ep18 | Verdict |
|---|---|---|---|---|
| Original | +0.052 | stays stalled | -0.067 / -0.145 | fails |
| F2 alone | +0.079 | 37.7 mm | -0.046 / -0.131 | still fails |
| Output-side projection on the a1 row | +0.095 | 36.6 mm | -0.015 / -0.108 | rejected; also perturbs holds |
| G1+S1 | +0.317 | 53.6 mm | +0.334 / +0.071 | fixes stall and jam |
| E1 alone | +0.061 | 32.1 mm | +0.034 / -0.145 | only un-freezes (arm action 0.06 → 0.51) |
| Submitted (G1+S1+E1+F2) | +0.342 | 55.6 mm | +0.458 / +0.113 | submitted |

A plain output bias gives the same hold effect as F2 but leaks into the approach, so I kept the gated version.

**EXPECTED**

- **Stall and jam.** ep6 and ep16 flip from pressing down to lifting. ep18 is weaker (+0.113) and may still rely on its late re-grasp.
- **Holds.** Target holds rise by +3.9 mm on average. ep1 goes from 43.1 to 50.2 mm and ep2 from 43.7 to 50.6 mm, so the smallest recorded margin grows from about 3 mm to about 10 mm. Only ep3 drops (67.6 to 63.9 mm), because it loses an accidental upward push.
- **Tipped cubes.** The arm starts the learned raise-and-re-open cycle; whether the re-grasp then succeeds is unknown, but it cannot be worse than frozen.
- **Side effects.** First-approach actions change by 0.0005 on average (max 0.004). Clean grasp formation changes by 0.01-0.07. Across the 88 training holds none is lowered by more than 1.7 mm (mean +2.6 mm).
- **Success rate.** I expect target success to move from the recorded 85% to roughly 90%, plausibly 85-95%. Training should stay near 91%.
- **Robustness.** The three input edits do not depend on cube mass. F2 is a fixed offset sized for this cube: harmless for a lighter one and partial for a heavier one.
- **Not addressed.** Three things remain:
  - corner-pinch drops on diagonal cubes (ep0 and ep8, which recovered);
  - the early closing when the hand is stopped by the heavy cube;
  - the sideways misalignment at descent.
- **Residual risk.** In ep1 the gripper command alternates more under the edit (a7 > 0 in 53% of steps, down from 83%), though the integrated command stays at 0.8 or above.

**CODE**

Runs 46 (kinematics and normalisation constants), 66 (load feed-forward via `build`), 73 (`build2` = G1+S1+E1+F2) and 74 (save to `/work/edited`, copy in `/work/best_2`) computed and saved the submitted edit. Runs 81 and 90 confirmed the saved files match it; runs 80-91 changed no weights.