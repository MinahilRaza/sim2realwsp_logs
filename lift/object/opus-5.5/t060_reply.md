HYPOTHESIS: The target cube is larger (half-size 2.40–2.50 cm vs 2.00–2.20) and much heavier. Once grasped, its extra weight pulls the arm down, and the policy only corrects height in proportion to how far it has dropped. The network also reads the wider-open fingers as a weaker grasp and holds the cube lower still. Together these leave target episodes at the 0.84 m success threshold. A separate, smaller share fails because the open fingers land on the larger cube during the approach.

FINAL ANSWER

**DIAGNOSIS**

- **What changed.** The target uses the same robot with the same arm dynamics, but the cube is bigger and heavier.
- **Why the carry is low.** Carrying needs a steady holding action, and the extra weight raises it by a lift-equivalent of about 0.069. The policy has no anticipation of this weight. It only produces more lift once the arm has sagged, so the target cube is carried about 1 cm lower than in training (cube z 0.852 vs 0.862).
- **Finger reading.** The larger cube stops the fingers earlier. The network then receives finger readings between its "holding" and "open" ranges, and it responds by holding lower.
- **Failures.**
  - ep10 and ep15 end at 0.837 m.
  - ep1, 3, 8 and 9 end only 3–6 mm above the threshold.
  - ep2 fails differently: the open fingers land on the larger cube's top, the cube is never lifted, and the policy loops through failed regrasps. This never-lifted mode never appears in training, where all 9 of 100 failures are drops after lifting.

**EVIDENCE**

- **Weight estimate.** I re-derived the extra weight independently (run 56) with a joint-dynamics model of the data, fitted on training carry steps (R² ≈ 1.000 per joint). Expressed as an action offset, the extra load is [0, −0.093, −0.006, 0.049, −0.001, 0.048, −0.001]. Its lift-equivalent is 0.0692 (bootstrap 0.068–0.071), matching the earlier estimate of 0.0689.
- **Sag decomposition.** I built a 7-joint equilibrium model (runs 48–49): fitted arm kinematics (R² ≥ 0.97) plus the policy's own sensitivity to consistent arm displacements.
  - It explains the carry-height gap between each target episode and its training twin: −9.4 mm predicted vs −9.2 mm observed (medians).
  - The extra weight accounts for −3.5 mm.
  - The finger reading accounts for −4.4 mm median, up to −26 mm when the cube is caught on an edge.
  - Other perception terms are near 0.
- **Discarded estimate.** A simpler 1-D raise test overstated the rise (11.5 mm) and was discarded.
- **Grasp-mode gate.** Hidden unit 125 in the second layer acts as a grasp-mode switch. It turns on within 1–2 steps of first two-finger contact and 5–6 steps before lift-off, and it is near −1 throughout the approach.

**FIX** (submitted as E2: W2[0:7,125] += 0.726·dA and b2[0:7] += 0.726·dA)

- **What it does.** The edit adds a feedforward of 1.452·dA, where dA is the extra-weight action offset. Because it is gated by unit 125, it is about 0 during the approach and fully on during carry.
- **Kind of edit.** It changes what the policy anticipates, using its own grasp representation. It is not a bypass controller, it does not touch the gripper command, and the approach actions change by at most 0.005 (99th percentile).
- **Why 1.452 and not 1.** dA itself cancels the extra weight. The remaining 0.45·dA stands in for the finger-reading effect. Adding the network's own response to a size-corrected finger reading, through the same gate, predicts the same height (+5.2 vs +5.0 mm). That response would also shift the arm 4 mm sideways and move joints 0, 2 and 6, so the gravity direction alone is cleaner.
- **Alternatives compared.**

| Edit | Target carry rise | Approach / other side effects | Outcome |
|---|---|---|---|
| E1 (dA only) | 3.5 mm | approach unchanged | predicted target minimum 0.8413 |
| E2 (1.452·dA, submitted) | 5.0 mm | approach unchanged | predicted target minimum 0.8433 |
| Finger-input shift / scaling | — | approach actions change 0.07–0.12 | rejected |
| Closure-scaled finger reading | only 2.1 mm | arm actions change ~0.25 and gripper command drops in regrasp states | rejected |
| Restore full training height (×2.6) | — | increment as large as the policy's own carry actions | rejected |
| Perceived-height shift via input bias (earlier) | — | approach actions change 0.03–0.04 | rejected |

**EXPECTED**

- **Recorded episodes.**
  - Target: all 19 lifted episodes are predicted above 0.84 m (minimum 0.843; ep10 and ep15 rescued), i.e. 19/20.
  - Training: carry rises about 4.5 mm and nothing outside carry changes, so success should stay near 91%.
- **Remaining margin.** The gate is less saturated in target carry, so E2 delivers 90–95% of its feedforward there; the predictions above already allow for this. The margin is modest (3–4 mm in the weakest cases).
- **What is not fixed.** Approach collisions (4 of 20 target episodes, 1 fatal) and drops after lifting are not addressed.
- **Estimate for 200 unseen target episodes.** About 88–95%, up from about 85%, with moderate confidence (standard error of roughly 3.5 points at n=200).
- **Robustness.** The fix is a constant feedforward, so a heavier cube still benefits and a lighter one is only carried slightly higher.

**CODE**

- The edit was first computed and saved before run 40, from dA and the scale factor s_fac. The numbers of those runs were lost in the context reset.
- Run 56 independently re-derived dA.
- Run 57 recomputed the edit from dA and s_fac, asserted it is identical to /work/best_2, and saved it (copy in /work/best_final).
- Supporting analyses: runs 42, 47–55 and 58.