HYPOTHESIS: The target cube is about 17% larger and 4.8 times heavier, and the policy — whose hold is a finite-gain height feedback that also follows the finger opening — carries it about 1 cm lower, at the edge of the 0.84 m success height; a second, smaller loss comes from the policy's habitual sideways offset over the cube, which the larger cube no longer tolerates.

FINAL ANSWER

I repaired the hover-height failure with one targeted edit to the output layer. The edit could not be run in either environment, so its effect is a prediction from forward passes on the recorded rollouts. The sideways-collision failure is not fixed.

**DIAGNOSIS**

- **What changed in the target.** The cube is larger (half side 2.38–2.48 cm against 1.98–2.17 cm) and about 4.8 times heavier. The arm, controller and observations are unchanged: free motion before the grasp is identical in both environments, and the recorded actions equal the policy's forward pass.
- **Main failure: the cube is held too low, not dropped.** In target episodes 10 and 15 (failures) and 1 and 3 (lucky successes) the cube stays firmly in the gripper but hovers at 0.838–0.842 m, flickering across the 0.84 m threshold. Three effects add up to roughly 1 cm:
  - **Load.** The policy holds height with a finite-gain feedback (about 13 lift-command units per metre), so the heavier cube pulls the equilibrium down about 3 mm.
  - **Finger reading.** The hold posture follows the finger opening linearly (0.37 mm lower and 0.73 mm further forward per mm of opening). The larger cube reads wider, most of all in corner-to-corner grasps (6.9 cm), which hover lowest.
  - **Grip position.** The cube sits about 3 mm lower in the fingers.
- **Secondary failure: a finger lands on top of the cube during descent.** The grip site stays off-centre in y by about 0.4 cm plus 0.35 times the cube's y position. This habit exists in training too; the wider cube turns it into collisions more often and makes recovery slower.

**EVIDENCE**

- **Outcomes.** Target success is 17/20 against 91/100 in training. Target failures are two "held but low" and one "never lifted"; all nine training failures are "lifted, then lost".
- **Hover height (steps 300–499, held episodes).**

  | | Training | Target |
  |---|---|---|
  | Cube z | 0.8635 m | 0.8504 m |
  | End-effector z | 0.8640 m | 0.8542 m |

- **Load.** A per-joint fit of joint motion against action and velocity (r² > 0.99, same action gain in both environments) gives the action needed to stand still while holding:

  | Joint | Training | Target |
  |---|---|---|
  | 1 | −0.025 | −0.118 |
  | 3 | +0.011 | +0.058 |
  | 5 | +0.013 | +0.059 |

  As a scalar lift command this is 0.0175 against 0.0843, a ratio of 4.8.
- **Equilibrium model check.** I measured the policy's response matrix on hold states by finite differences and predicted the training-to-target posture shift from load plus finger reading. Predicted end-effector shift is (11.4, −2.6, −8.6) mm; observed is (11.7, −2.2, −9.3) mm. Predicted joint shifts are +0.040 and +0.056 rad on joints 1 and 3; observed are +0.042 and +0.057.
- **Localisation.** Second-layer unit 125 is the policy's grasp-mode unit: about −0.97 during the reach, +0.99 (training) and +0.94 (target) while carrying, and at least 90% on in every target episode's carry phase. It is the largest single contributor to the switch in lift command between reach and carry (+0.124 of 0.867), and its existing output weights already point along the load direction (cosine 0.66).
- **Collisions.** 4 of 20 target episodes collide, all with a y offset of at least 1.4 cm; first lifts are at steps 148, 162, 290 and never. In training 10 of 100 collide and 3 of those fail.

**FIX**

- **What I changed.** I added the vector f/2 to the seven arm entries of `W2[:, 125]` and to the seven arm entries of `b2`, where f is four times the measured extra standstill action: f = 4 × [0.0004, −0.0928, −0.0058, 0.0473, −0.0003, 0.0461, −0.0020]. The output therefore gains f·(1 + h125)/2: essentially nothing during the reach and the full f in grasp mode. The gripper channel and all other weights are untouched (14 entries changed in total).
- **Kind of edit.** It strengthens a pathway the policy already has (how hard its grasp-mode unit drives the lifting joints). It is a constant lift term gated by that unit, not a new controller in repurposed units, and the learned height feedback is left intact (stiffness 13.05 before, 13.5 after).
- **Why four times.** One multiple cancels the measured extra load (+3.4 mm). Four restores the mean target cube height to the training mean and lifts the lowest recorded hold above training's 5th percentile. Five would add 3.5 mm but put typical grasps above the 99th percentile of hold heights seen in training.
- **Alternatives compared** (predicted with a per-episode equilibrium solver; original target cube height is 0.8505 m mean, 0.8388 m lowest):

  | Fix | Target hover change | Target cube z mean / lowest | Training hover change | Reach action change |
  |---|---|---|---|---|
  | Unit-125 lift boost, 4× (chosen) | +13.6 mm | 0.8641 / 0.8542 m | +13.3 mm | 0.0004–0.0014 |
  | Scale unit 125's own output column ×3 | +14.9 mm, but 18.6 mm sideways | 0.8654 / 0.8531 m | +18.0 mm | 0.0007–0.0024 |
  | Rescale finger readings by size ratio | +3.4 mm | 0.8539 / 0.8439 m | +1.9 mm | 0.096–0.098 |
  | Ungated output bias, 4× | +13.7 mm | 0.8642 / 0.8544 m | +13.3 mm | 0.036–0.038 |
  | Scale output rows of joints 1, 3, 5 ×2 | +0.3 mm (solver did not converge) | 0.8507 / 0.8403 m | −0.5 mm | 0.026–0.027 |

- **Sideways offset: tested and left alone.** A perceived-offset correction on the gripper-to-cube y reading persists into the grasp, where +1 cm cuts the lift-off lift command from 0.087 to 0.019. Three input-rescaling variants reduced the offset slope only from 0.40 to 0.25–0.28 and changed the gripper command or descent in the approach, which I cannot test.

**EXPECTED**

- **Target.** Predicted hover rise is 13.6 mm (11.8–15.6 mm across the 19 held episodes), with no recorded hold below 0.85 m. If the boost acts 30% weaker than modelled, the lowest is still 0.850 m. The four low-hover episodes (1, 3, 10, 15) should become secure. Episode 2 (collision) should still fail.
- **Success rate.** I expect roughly 90–95% in the target, up from 85%. This is a prediction, and 20 episodes carry a standard error of about 11 points, so the uncertainty is large.
- **Remaining failure.** About one target episode in five is exposed to a sideways collision and roughly a quarter of those fail; this is not addressed.
- **Training environment.** The hover should rise by about 13 mm to a cube height of 0.877 m. I expect success to stay near 91%, since its failures are edge grasps slipping out, which the edit does not touch.
- **Robustness.** The boost is tied to the policy's own grasp-mode state, not to thresholds or particular episodes. A 20% change in cube mass should move the hover by about 3 mm, and a 1 mm change in cube half-size by under 1 mm.

**CODE**

- Run 8 computed the standstill actions.
- Run 16 computed the extra-load vector.
- Run 20 defined the boost and compared the alternatives.
- Run 27 ran the pre-save checks.
- Run 28 computed and saved the submitted edit to `W2` and `b2` (copy in `/work/best_1`).
- Run 31 verified the saved files.