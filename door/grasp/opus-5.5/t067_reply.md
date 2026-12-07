HYPOTHESIS: The target gripper's fingers are much weaker. During the final approach, finger 1 (the one on the handle side) is pinned by the lever while the arm keeps pushing, and during the hold the lever forces it fully open while finger 2 closes completely. The policy judges how open the gripper is from finger 2 alone, so it neither backs off when finger 1 is stuck nor recognises the lopsided grip as a grasp.

FINAL ANSWER

**DIAGNOSIS**

- **What differs.** Only the gripper. The first observation of every target episode is identical to its training twin, and the arm tracks its commands identically in both environments. The target fingers are weaker and slower: peak finger speed is 0.053 m/s against 0.157 in training.
- **First failure, the deep jam (target only).** The policy closes the gripper while it travels, then opens it within 5 cm of the handle and moves sideways along the finger axis toward the lever. Finger 1 is always on the lever's side. With a strong finger, the lever is pressed down and slips into the gap. The weak target finger is pushed back instead and pinned (ep5, ep7, ep9, ep16). The policy's push depends almost entirely on how open finger 2 reads, and finger 2 opens freely. So the policy keeps pushing at full strength and keeps finger 1 pinned.
- **Second failure, the weak hold (target only).** The lever forces finger 1 fully open (40 mm) while finger 2 closes completely (0 mm). The policy reads finger 2 at 0 as "nothing grasped" and roughly halves its pull. In ep1 the door reached 0.303 rad and then sagged back to 0.271.
- **Third failure, the shallow jam (already present in training).** In ep14 both fingers are fully open and the lever ends up beside finger 1. This is the same failure as all 6 training failures and is not caused by the new gripper.

**EVIDENCE**

- **Deep jams are new.** Episodes with at least 20 steps of finger 1 below 25 mm while finger 2 is open: 0 of 100 in training, 3 of 20 in the target (two more target episodes show short ones).
- **The weak finger yields to the push.** I modelled the recorded data (not the network) with the lever beside a still-opening finger 1:
  - In the target, finger 1 opens at only 0.08 mm/step when the sideways push exceeds +30 mm (342 states). The pattern holds without ep5: median 0.03 mm/step.
  - It opens at about 1 mm/step when the push is between +10 and +30 mm, and at 1.45–2.5 mm/step whenever the push along the approach axis is above −3.
  - In training, finger 1 opens at 1.0–1.4 mm/step at every push level.
- **The push follows finger 2.** Varying only the finger-2 reading on recorded states gives:

  | Finger-2 reading | Sideways push |
  |---|---|
  | −0.040 (fully open) | +29 to +39 mm |
  | −0.020 (half open) | +10 to +27 mm |
  | −0.010 | about 0 mm |

  Training states follow the same curve. The two recorded target escapes (ep7 at step 88, ep16 at step 50) happened when this push dropped.
- **The hold.** In ep1 the pull fell from 53 to 21–24 as finger 2 drifted to −0.3 mm. Its training twin, holding at fingers [15, −4] mm, kept pulling at 30–38.
- **Failure types.** All 6 training failures are shallow jams.

**FIX**

- **The edit.** In the first layer, the finger-2 input is replaced by the negative of the finger-1 reading, for all units: W0[:,61] = 0, W0[:,60] −= (s1/s2)·W0[:,61], b0 −= (m1+m2)/s2·W0[:,61]. Here s1, s2 and m1, m2 are the input normalisation's standard deviations and means for the two finger readings. This is an input-pathway edit: it changes what the policy reads, not how it acts, and adds no gating.
- **Why it is safe where nothing is wrong.** When the fingers open symmetrically, which covers almost all free motion, the edit changes nothing. It only acts when finger 1 differs from finger 2, which is the physical signature of the problem.
- **Effect in jams.** The policy now sees the pinned finger and backs off. Sideways push changes: ep7 +36 → −26, ep5 +38 → +21, ep16 +33 → +10, ep9 −2 → −38 (a retreat). These match the pushes seen in the recorded escapes. Recorded deep-jam states that still fall in the stalling range drop from 297 of 342 to 18.
- **Effect in the hold.** Pull rises from 33.7 to 53.8 on average over target hold states; in ep1, at t300, it rises from 22 to 46.
- **Alternatives compared:**
  - **Reading the average of both fingers:** too weak. ep5 stays at +33 and 230 of 342 jam states still stall.
  - **A gated reflex unit:** jam pushes barely changed (ep5 +38 to +49).
  - **Scaling down the sideways output by 0.7:** alone, 128 of 342 jam states still stall and the hold gets slightly worse. A pure sideways version raised ep5's push to +46, because jam actions are saturated before clipping.
  - **Opening the gripper earlier:** rejected, because the fingers open at the same speed in both environments.
  - **Remapping only selected units:** pointless. The jam relief and the side effect run through the same units (correlation −0.53).

**EXPECTED**

- **Target.** The original policy succeeded in 17 of 20 episodes, about 85%. I expect about 88–93%, because the deep jams and the hold sag should be fixed. Shallow jams (about 5–6%, already present in training) will remain.
- **Uncertainty.** This prediction is not well tested: I could not run any new episodes, and 200 episodes carry about ±3.5 points of standard error.
- **Robustness.** The edit has no thresholds or set points, and its effect scales with how far finger 1 lags, so it should keep working if gripper strength or door placement varied.
- **Side effects in clean runs.** In clean approaches the sideways push changes by a median of 1.8 mm per episode in training and 0.7–5.3 mm in clean target episodes.
- **Side effects in later phases.** In training, pull and hold effort rise by 8–19% and the gripper commands "close" more often. Turning effort falls by about 6%, which costs roughly 5 steps. In the grasp stage the edit adds about 13 mm of sideways push; the data show such a push re-centres the lever, so this looks harmless or helpful.
- **Training environment.** I expect about 94%, unchanged, because the training failures are shallow jams where the edit has no effect.

**CODE**

- Run 49 defined `build_alpha` and the normalisation constants it uses.
- Run 65 recomputed the edit from the original weights with `build_alpha(1.0)` and saved W0 and b0. The result is identical to /work/best_1 and is also copied to /work/best_final (run 66).