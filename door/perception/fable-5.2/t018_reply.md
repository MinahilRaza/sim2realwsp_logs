HYPOTHESIS: The target environment's handle_pos sensor reads +1.0 cm too far along world x (constant in every episode and at every step) and adds white 3 mm noise per axis; both errors pass into handle_to_eef_pos, so the policy positions the gripper about 1 cm off and is blocked short of the handle in about a third of episodes.

FINAL ANSWER

I corrected the policy's first-layer bias `b0` to cancel a constant +1 cm sensor offset on the handle position. I could not run episodes, so the success rate is a prediction: I expect roughly 85–94% in the target environment, up from 14/20 in the recorded rollouts.

**DIAGNOSIS**

- **What changed:** the target environment has a faulty handle-position sensor. `handle_pos` (obs 3–5) reads the true position plus a constant +1.0 cm along world x, plus white Gaussian noise of 3.0 mm std per axis. `handle_to_eef_pos` (obs 10–12) is still `handle_pos − eef_pos`, so it carries the same error.
- **What did not change:** the handle is physically where it was, no other observation field is corrupted, and the arm responds to actions as in training.
- **Why the policy fails:** it regulates the biased reading, so the gripper approaches about 1 cm off along x. In roughly a third of episodes it is then blocked about 4–5 cm short of the handle along world y and never turns it. This is the policy's existing rare failure mode (2 of the 20 matched training episodes) made common.
- **Role of the noise:** minor. It produces small zero-mean action jitter that the arm mostly filters out.

**EVIDENCE**

- **Outcome:** target success is 14/20 against 18/20 on the same initial states in training (94/100 overall); mean return is 254.5 against 346.5.
- **Only the handle fields differ at t=0:** by up to 1.6 cm, with every other field identical.
- **Bias and noise measured against a kinematic model:** I fitted the true handle position from `door_pos`, hinge angle and handle angle on clean training data (rms error 0.02 mm, max 0.2 mm). Target readings minus this model give:
  - a bias of (0.00995, 0.00000, −0.00002) m with standard error 0.00003 m;
  - 0.1 mm spread across episodes and no change over the episode;
  - no dependence on handle position (so an offset, not a scale error), and 0.7 mm spread if expressed in the door frame (so a world-frame offset);
  - residual noise of 3.0 mm std per axis, with lag-1 autocorrelation about 0 and excess kurtosis about 0.06.
- **The handle is physically unchanged:** target rewards match the model handle position to 3e-5 rms but disagree with the observed one by 9.3e-3 rms.
- **Nothing else changed:** second differences of all other position fields match training, and early free-space joint dynamics match joint by joint.
- **Failure signature:** episodes 5, 7, 9, 11 and 19 end about 4.9 cm from the handle along y with the handle unturned; episode 12 stalls at 0.51 rad; episodes 0, 8 and 16 succeed late (handle engaged at steps 243–286 instead of about 90).
- **Closed-loop displacement:** in the ten episodes that engage on time, the gripper sits on average 0.8 cm further along +x relative to the true handle than in the matched training episode.
- **Inside the network:** the bias shifts all 256 first-layer pre-activations by a fixed vector (mean magnitude 0.059, max 0.24), about two thirds through the obs-10 column and one third through obs-3. The handle inputs never approach the clip limit (max 4.8 against 10).
- **Bias versus noise in the actions:** on recorded target observations the bias alone causes an rms action error of 0.18 on joint 4 and 0.15 on the gripper; the noise alone causes 0.06 and 0.05.

**FIX**

The edit is `b0 ← b0 − (W0[:,3]·0.01/σ₃ + W0[:,10]·0.01/σ₁₀)`, where σ is the normalisation standard deviation of each input. Only `b0` changes (largest change 0.237). It is a correction of what the policy reads from its inputs, not an override: the network computes exactly what it would on an unbiased reading, and every learned weight is kept.

Causal checks on the recorded target observations:
- **Exactness:** the edited policy matches the original policy on bias-removed observations to 2.3e-6.
- **Strength sweep:** rms error against the intended action is 0.097 at strength 0, 0.057 at 0.5, 0.033 at 1.0 (the minimum, and the noise-only floor), 0.058 at 1.5 and 0.101 at 2.0.
- **Not reducible to a few units:** correcting only the 10 most-shifted units leaves 0.079, and the top 100 leave 0.036.

Alternatives compared (rms error against the intended action on target observations, and rms action change on training observations):

| Fix | Target error | Training change |
|---|---|---|
| Unedited | 0.097 | 0 |
| A: first-layer correction (submitted) | 0.033 | 0.075 |
| B1: average compensation in `b1` | 0.037 | 0.074 |
| B2: average compensation in `b2` | 0.052 | 0.085 |
| C: read handle x from the door sensors | 0.368 | 0.235 |

- **B1 and B2** are worse because the bias effect is state-dependent after the tanh layers.
- **C** fails because the door sensors carry no information about door rotation, handle angle or hinge angle in that coordinate.
- **Noise left untreated:** no exact first-layer edit removes it, because door rotation is observable only through the noisy reading and handle height depends on the sine of the handle angle. Noise on x causes most of the jitter (0.022 rms against 0.007 for y and 0.010 for z), and fusing the x and y readings geometrically would cut it by only about 17%.

**EXPECTED**

- **Target environment:** after the edit the policy sees an unbiased handle reading with 3 mm noise, so I expect success near the training level of about 94%, possibly a few points lower because of the noise.
- **Evidence on noise tolerance:** the ten target episodes that engaged on time did so as quickly as in training despite the noise. An open-loop upper bound puts noise-induced gripper drift at 1.7 mm rms (worst case 3.8 mm) over the approach; the policy's own feedback should make it smaller, but I cannot rule out a small cost.
- **Robustness across initial states:** the correction is a constant that does not depend on door placement or rotation.
  - With the sensor fault added synthetically to all 100 training episodes, the edited policy reproduces the original clean actions to 8e-8 with bias only, and to 0.025 rms with noise (0.021–0.034 per episode, no mean offset).
  - On the target data the residual is 0.02–0.05 in every episode and task phase.
  - The 20 target episodes span the full 0.25 rad door-rotation range.
- **Direction check:** on target approach steps the edit commands a gripper shift with a negative x component on 99–100% of steps, as predicted. It is not a pure x move; it also has a downward component 0.5–0.8 times as large, which I take to be the policy's own response to the corrected reading.
- **Training environment:** success should drop, because the edited policy now aims 1 cm off in the opposite direction there. The two environments differ only by an offset the policy cannot observe, so no single setting is exact for both. I have not tested how sensitive the policy is in that direction.
- **Discarded result:** the gripper-drift numbers in run 15 came from an unstable velocity model and are invalid; run 16 redid them with a stable per-joint model.

**CODE**

- Run 14 computed and saved the submitted edit (`b0` only), using only the original weights and the normalisation constants.
- Run 17 verified that the submitted tensor equals the formula and that all other tensors are unchanged.
- Supporting analysis: runs 1–10 (diagnosis), 11 (localisation and strength sweep), 12 (alternatives), 13 (offline checks), 15–16 (noise assessment).