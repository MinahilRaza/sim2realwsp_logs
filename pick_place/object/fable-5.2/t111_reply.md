HYPOTHESIS: The target carton is shorter but not narrower (height 0.77×, width unchanged), so the policy's timed, height-blind finger closing narrows the fingers to the carton's width while the pads are still at or above its lowered top edge; the fingers then land on or pinch the top instead of gripping the sides.

FINAL ANSWER

**DIAGNOSIS**

- **What changed:** the carton in the target environment is shorter. Its origin rests at z = 0.8624 m (training 0.8808 m), putting its top about 12.0 cm above the bin floor instead of 15.6 cm. Its width is unchanged. Arm, observations and actions are identical; matched seeds follow the same path until first contact.
- **How the policy grasps:** the approach is a forward-and-down glide in world coordinates. Closing is keyed on timing and horizontal alignment, not height. The finger closing itself helps drive the dive, and a stall then triggers clamp-and-lift.
- **Why it fails:** with the top 3.6 cm lower, the same closing schedule narrows the fingers to carton width (half-gap 21–28 mm) while the grip site is still 0–1.5 cm below the top, or above it. The fingers land on the top, pinch it, or grip too high; the carton tips or slips out. Far cartons (strongly tilted hand) are hit hardest because their continuous closing starts 1–3 cm above the top.

**EVIDENCE**

- **Outcome separation:** all 10 target failures first touch the carton with the grip site at most 1.53 cm below the top; all 10 successes touch at 1.75 cm or deeper.
- **Failure detail:** in seed 25 the fingers pinched the top at a 15 mm half-gap and the carton hung tilted 9–16° before dropping. In seed 15 the fingers closed above the top level, lifted the carton 7.5 cm and lost it.
- **Width unchanged:** the half-gap in a stable lifted grasp has a target-to-training ratio of 1.00 on matched seeds, against a height ratio of 0.77.
- **Deep is benign:** target successes grip at 2.3–3.1 cm and reach 2.4–3.4 cm before lifting (6 of 10 at 3.1 cm or more). Recorded cases that were deep with fingers still wide succeeded 11 of 12 times.
- **Dive depends on finger motion:** recorded descent is about 1 mm per step with open, static fingers and 4–5 mm per step while closing (seeds 1, 4, 39).

There is no simulator, so the candidate comparisons below come from a free-space closed-loop model that I fitted to the recorded data. It combines per-joint tracking (dq ≈ 0.0025·a + 0.034·qd, matching a kp-50 critically damped controller), forward kinematics accurate to 0.43 mm, and a finger response to the integrated sign command. Its hand-height error is about 0.5 cm over 10–20 steps and it has no contact, so "palm first" and "abort" are predictions, not observations.

Modelled approaches to the short carton (100 training initial states with the carton height replaced by the target value), classified by the depth at which the half-gap first reaches 30 mm:

| Policy | Too shallow (<1.75 cm) | Good (1.75–3.3 cm) | Palm first (>3.3 cm) | Abort |
|---|---|---|---|---|
| Original | 93% | 5% | 2% | 0% |
| C3, depth-only gate (previous edit) | 0% | 6% | 77% | 17% |
| Submitted interlock | 0% | 72% | 26% | 2% |

On the 20 recorded target approaches the submitted interlock gives 0% shallow, 85% good, 15% palm first and no aborts; all 10 failures move to closing at 2.2–3.8 cm.

**FIX**

This is a small hand-built interlock on the gripper output, written into three low-importance units. It is an override in the sense that it is not learned behaviour, but it only vetoes one action in one corner of state space and leaves the policy's own reach, dive, clamp, lift, carry and release intact.

- **h0 unit 229** = tanh(250·(eef_z − top_z + 0.014)), with top_z = 0.8 + (52/27)·(milk_z − 0.8). It reads +1 when the grip site is shallower than about 1.45 cm below the carton top. The top is estimated from the carton's own height, so the rule scales with carton size.
- **h0 unit 75** = tanh(500·(0.035 − half-gap)), using gripper_qpos. It reads +1 when the fingers are already narrower than 35 mm.
- **h1 unit 190** = tanh(3·(h0[229] + h0[75] − 1)), about +1 only when both hold.
- **Output:** W2[7,190] = −5 and b2[7] −= 5, so the gripper output is pushed by about −10 (open) only when the site is too shallow and the fingers are already narrow. Measured push: −9.97 in that corner, −0.04 or less elsewhere.
- **Old roles:** the previous contributions of the three units are folded into b1 and b2 at their mean activation. They are among the least important units by mean ablation (rms output effect about 0.017).

Alternatives compared:
- **Re-referencing bias shift, input gain, gripper bias:** rejected earlier. The close command has almost no height dependence, so there is nothing to re-reference, and the gain and bias variants disturbed holds or post-placement actions.
- **C3, depth-only gate:** this was the saved edit at the start of this session. Holding the fingers fully open slows the dive, lets the lift macro fire before release (seed 8, a recorded success, aborts in the model), and makes the palm arrive before the fingers.
- **Roll-aware gate:** rejected. Adding the roll term shrinks the 20-episode separation margin from 0.39 cm to 0.07 cm.
- **Width threshold 35 / 35.5 / 36 / 37 mm:** 35 mm chosen. Modelled aborts rise to 8% at 36 mm and 13% at 37 mm, and at 35 mm the fingers still stay at 32.3 mm or wider while crossing the top, clearing the 29.7 mm widest failing touch.
- **Depth offset 0.010–0.016:** 0.014 chosen, erring deep, because narrow-and-shallow failed 10 of 10 while deep-and-wide is benign.

**EXPECTED**

- **Target:** the proven failure (narrow fingers at shallow depth) should be largely removed. I expect roughly 65–80% success, but this is a judgement from forward passes and a fitted model, not a measurement.
- **Remaining losses:** far cartons with a strongly tilted hand (those seeds succeed only 36% in training), the modelled 2% aborts (the policy does retry after a drop, as seed 25 shows), and any harm from the palm reaching the top a step or two before the fingers.
- **Training environment:** the interlock delays closure by about 1 cm on the tall carton (modelled 60% good, 39% palm first, 1% abort), so training success may dip somewhat below 85%.
- **Robustness:**
  - Cartons 8 mm shorter or taller: 0% shallow, 1–2% aborts.
  - Model arm and finger rates scaled ±20%: shallow at most 1% in every case; palm first moves between 2% and 59%, and aborts reach 11% with the slower arm.
  - Horizontal alignment at the delayed closure matches recorded successes (median 0.43 cm forwards, 0.63 cm sideways).
  - Single-step side effects: lifted-hold command flips 0.0%; near-floor hold close share 0.88 → 0.865 in the target; arm actions change by 0.01–0.02 on average.

**CODE**

The submitted edit was computed and saved in run 103, which is self-contained. Run 110 confirmed that /work/edited equals /work/best_3 and a fresh construction. The constructor was defined in run 96 (first version in run 93), the model was built and validated in runs 85–90 and rebuilt in run 96, and the candidates were evaluated in runs 91–109. The earlier C3 edit from run 66 is superseded.