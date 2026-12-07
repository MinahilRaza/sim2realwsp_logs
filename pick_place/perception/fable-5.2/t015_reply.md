HYPOTHESIS: The target environment mis-reports the carton position by a constant world-frame offset of about (+1.5 cm, +1.5 cm, 0) plus 3 mm white noise, entering milk_pos directly and milk_to_eef_pos rotated into the gripper frame; the policy servoes its hand on the shifted reading, ends up about 2 cm off the real carton along the finger-closing axis, and misses or delays the grasp.

FINAL ANSWER

**DIAGNOSIS**

The target environment has the same robot, dynamics and task; only the carton-position observation is corrupted.

- **What changed:** each step a perturbation delta(t) = b + n(t) is added to the observed carton position. The offset b is about (+0.015, +0.015, 0) m in the world frame; n is white Gaussian noise with std 3 mm per axis.
- **Where it enters:** `milk_pos` reads true + delta, and `milk_to_eef_pos` reads true + R(eef_quat)ᵀ·delta, using the same sample. No other field differs.
- **Why the policy fails:** it positions the hand almost entirely from `milk_to_eef_pos`, so it brings the hand to the observed carton rather than the real one. The real carton then sits about 2 cm off-centre along the finger-closing axis, and a finger comes down on or beside the 5 cm carton instead of straddling it. Grasp is late or never happens, and everything after it is lost.
- **The noise is not the problem:** it adds only zero-mean action jitter and does not shake the hand.

**EVIDENCE**

- **Dynamics are unchanged:** joint response to commands agrees within about 2% per joint, and at step 0 every field of matched episodes is identical except the carton position.
- **Offset size:** two independent estimates agree.
  - Matched untouched steps give (0.0148, 0.0149, −0.0002) m, with per-episode means within about 1 mm and no dependence on carton position.
  - The true hand–carton distance recovered from the reward gives (0.0151, 0.0148, −0.0002) m in every time window from step 0 to 499, with 3.0 mm residual.
- **Noise:** std 2.9–3.0 mm per axis, Gaussian (kurtosis about 3), uncorrelated in time and across axes.
- **Same sample in both fields:** R·m2e + eef_pos − milk_pos matches training to 5e-4, and at step 0 R·m2e equals the milk_pos perturbation to 3e-8.
- **Where the target failures break:** grasp is delayed by 50–300 steps or never reached in 9 of the 10 failures (seed 19, which also fails in training, grasps and lifts on time but never carries); the 10 successes keep training timing.
- **Grasp geometry:** in training the carton centre is at y = +0.5 cm on the closing axis at grasp (10–90%: −0.2 to +1.4 cm). In target the hand hovers with the true y typically 2–4 cm.
- **Pathway**, from applying the offset to clean training states (rms change in joint actions before the grasp):

  | Perturbation | rms action change |
  |---|---|
  | offset via `milk_to_eef_pos` columns | 0.25–0.38 (joints 0 and 2) |
  | offset via `milk_pos` columns | about 0.04 |
  | 3 mm noise alone | about 0.05, zero mean |

- **Noise is harmless:** high-frequency hand motion is 0.84 mm in target against 0.89 mm in training.
- **Units:** the offset shifts first-layer pre-activations by rms 0.15, up to 0.53 in units 164, 255, 246, 46 and 194. It is spread widely (the top 50 units carry 64%), so the input pathway is the right place to correct it, not a few units.
- **Orientation dependence:** in the gripper frame the offset's x component ranges from −1.9 to +1.7 cm as the hand yaws over about 125° and tilts up to 64°. A constant correction cannot work.

**FIX**

This is an input-pathway recalibration of the first layer: the policy's own computation now reads the carton position with the offset removed. Only `W0` (the four `eef_quat` columns) and `b0` changed; `W1`, `b1`, `W2`, `b2` are untouched. It is not an override or a gated controller.

- **`milk_pos` (exact):** b0 −= (W0[:, milk_pos] / σ) · b.
- **`milk_to_eef_pos` (orientation-aware):** R(q)ᵀb is quadratic in the hand quaternion, so I used an analytic first-order expansion c + G·q around the mean hand orientation near or holding the carton, q0 = (0.913, −0.314, 0.260, −0.031). The identity |q|² = 1 is used to cancel the mean second-order error. Then W0[:, eef_quat] −= (W0[:, m2e] / σ_m2e) · G · σ_q, and b0 −= (W0[:, m2e] / σ_m2e) · (c + G·μ_q).
- **Residual offset after the edit:** 1.2 mm mean and 6 mm max with the hand within 8 cm of an ungrasped carton; 0.5 mm mean and 3.1 mm max while holding. Both are below the 3 mm sensor noise.
- **One data-derived choice:** q0 and the cancellation term come from the hand orientations in the 100 training rollouts. A split-half test (derive on 50 episodes, evaluate on the other 50) gives the same error, 0.007–0.008, so this is not tuned to particular episodes.

Alternatives compared, as rms joint-action error near the carton before the grasp, against the action the original policy intends on clean observations:

| Candidate | rms error |
|---|---|
| no fix | 0.214 |
| output-bias shift (b2) | 0.141 |
| hidden-layer mean shift (b1) | 0.094 |
| constant first-layer bias only | 0.064 |
| orientation-aware expansion | 0.010 |
| orientation-aware expansion with unit-norm term (saved) | 0.007 |

The downstream fixes fail because the needed correction depends on hand orientation and state. With the saved edit, gripper sign flips fall from 3.6% to 0.09%.

**EXPECTED**

I could not run episodes, so the success rate is a prediction from forward passes, not a measurement. In the target environment the edited policy should behave like the original does in training plus harmless 3 mm noise, so I expect roughly 80–86% success (training is 86%; the standard error over 200 episodes is about 3.5 points).

- **Recorded target states:** rms action error against the original policy on exactly de-biased observations falls from 0.19 to 0.007. Every one of the 20 episodes is at or below 0.011, against 0.11–0.22 without the fix.
- **Independent check** (does not use my offset estimate in the reference): at step 0 of matched episodes the mismatch with the training action falls from 0.026 to 0.0115, against a noise floor of 0.0097. A strength sweep has its minimum at 1.0, and of eight offset directions only the +x,+y diagonal fits.
- **Across initial states:** over all 100 training initial states the per-episode error is 0.0025 median and 0.0135 worst.
- **If the offset differs somewhat:** a 20% scale error or a 3 mm error leaves 0.03–0.05, still four to six times better than no fix.
- **Training environment:** success there should drop, plausibly to something like the unedited policy's target rate, which I could not measure. The edited policy is now mis-calibrated by −b on clean observations (action shift about 0.21, the same size the offset caused in target). This is unavoidable, because nothing in a single observation distinguishes the two environments.

**CODE**

Run 13 computed and saved the submitted edit (`W0`, `b0`), with a copy in `/work/best_1`. It uses definitions from run 2 (matched-episode indexing), run 3 (field slices and rotation helper), run 6 (offset model and state masks), run 8 (quadratic forms for R(q)ᵀb) and run 9 (normalisation constants, original weights, check functions). Runs 9–12 and 14 hold the comparisons and robustness checks.