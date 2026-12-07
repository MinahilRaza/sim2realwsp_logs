HYPOTHESIS: The target handle/latch returns toward rest much harder than in training. It retracts at -0.005 to -0.008 rad/step under weak push, but turns at 0.008-0.012 rad/step under training-strength push. The policy's internal engagement coordinate sits about 20% too low in the target contact geometry, so its turn and pull push drops to about 30% of normal, and the handle stalls at 0.75-1.07 rad and springs back.

FINAL ANSWER

**DIAGNOSIS**
- Free-space motion and observations are identical in the target. Matched episodes diverge only at the first touch of the handle (steps 17-61).
- From that touch on the handle behaves differently. In training it moves 0.01-0.03 rad/step, while in the target it moves about 5e-5 rad/step. The door hinge is exactly 0 in the target (it wobbles by about 1e-3 in training).
- The target handle springs back. With weak push (strength S < 0.35, where S is the clipped arm action projected on the training mean turn push) it retracts at -0.005 to -0.008 rad/step; in training it stays put. With S > 0.5 it turns at 0.008-0.012 rad/step, close to the training rate of 0.010-0.016. So the handle is not impossibly stiff; it needs a sustained, training-level push.
- The policy under-pushes there. In 17 failed episodes the push in the turn phase is S = 0.07-0.27 with the eef 4-4.8 cm from the handle. In the three successes and the two near-misses it is S = 0.63-0.72 at 2.4-3 cm.
- The cause is an internal shift, not a sensor fault. I built an "engagement coordinate" in layer-1 space: the mean turn-phase activity minus the mean reach-phase activity from training data only. It reads 14.2 in training turn steps, 10-11.4 in stalled target episodes and 13.5-14.3 in the good ones. Its correlation with push strength across the 20 target episodes is 0.97. Finger positions are a near-pure integral of the policy's own gripper command (R² 0.997), so they are not a sensor fault.
- The pull phase is weak for the same reason. In the target, S_pull averages 0.35 against 1.11 in training, and 57% of steps are below 0.4 (0% in training). Episodes 0 and 7 turned the handle fully, then stalled or lost the handle (hinge 0.16-0.28).
- The door_pos[2] suspicion was an artifact (that input is constant at 1.1).

**EVIDENCE**
- Target success is 2/20 (10%), return 126; training is 94/100, return 347.
- The handle rate-versus-push table above shows the spring-back and the near-train-like rate under strong push.
- Replacing the finger, handle-to-eef and joint-velocity inputs by training turn means would restore the target push (clipped 1.02), but it changes training reach actions by 0.26-0.36 and has no physical justification.
- The deficit is spread over about 100 hidden units (top 10 = 18%, top 100 = 82%), so no small set of units carries it.
- In stalled episodes the handle climbs to about 1.07 at S = 0.6-1.0, then the eef slides from 3 to 5.6 cm away, the push collapses and the handle springs back (episode 3, steps 156-216).

**FIX**
- **Kind of edit:** a rank-1 update that amplifies the policy's own contact push in proportion to its own engagement coordinate. It uses no hand-written controller and no repurposed units.
- **Weights changed:** only `W2` rows 0-6 and `b2[:7]`.
  - `W2[:7] += 0.08 · u ⊗ v̂`
  - `b2[:7] -= 0.08 · u · (v̂·h_reach)`
- **Definitions:** `v̂` is the unit turn-minus-reach contrast in layer-1 space. `u` is the normalised average of the policy's own turn and pull push directions in training. `h_reach` is the mean reach-phase layer-1 activity, so the update has zero mean in the reach phase. The change in arm action is γ·u·(engagement coordinate), with γ = 0.08.
- **Choice of γ:** I fixed it before looking at the result by requiring the stalled episodes' clipped turn push to match training (1.0).
- **Untouched:** W0, b0, W1, b1 and the gripper row are identical to the original. A closed-form check against the network agrees to 5e-8.
- **Alternatives compared** (stalled-episode clipped turn push, with the change in training reach-phase actions):

| Fix | Turn push | Reach change |
|---|---|---|
| Global arm gain ×2 | 0.376 | 0.176 |
| Global arm gain ×3 | 0.403 | 0.263 |
| Scaling 14 turn-selective units ×3 | 0.478 | 0.092 |
| Scaling 14 turn-selective units ×5 | 0.606 | 0.181 |
| Finger-input substitution | 0.70 | 0.28 |
| Rank-1, turn direction only, γ 0.055 | 0.783 | 0.019 |
| **Rank-1, averaged direction, γ 0.08 (submitted)** | **0.933** | **0.031** |

- **Why the averaged direction:** turn-only at γ 0.08 left 12% of pull steps weak (0.082 vs 0.046 for the averaged direction), and the averaged direction lifts target pull strength to 1.02.

**EXPECTED**
- **Offline results.**
  - Target turn push rises from 0.32 to 0.95 (training 1.0).
  - Target pull push rises from 0.35 to 1.02 (training 1.11).
  - All 17 stalled episodes rise from 0.12-0.41 to 0.76-1.03 in the turn phase.
  - Approach states beyond 10 cm change by only 0.022 on average (|ΔA|, same as training).
  - Retreat states at 7-10 cm get a push of +0.43 that helps re-engagement.
- **Cost on training data.** Reach-phase change is 0.031 on average, with a maximum of 0.065 over 100 episodes. Turn-phase cosine is 0.895 and pull-phase cosine 0.927. The policy over-pushes in training (34% of arm-action entries saturated, against 9%). I cannot test whether training success stays near 94%.
- **Prediction.** I expect the target success rate to rise from 10% to roughly 40-75%. This is a forward-pass prediction with no simulator, so confidence is moderate. A 200-episode measurement has a standard error of about 3.5 points.
- **Residual risks.**
  - The target gripper command chatters about twice as much as in training (mean step change 1.11 vs 0.64), and finger closure correlates with the eef being farther from the handle (r = -0.43). I left the gripper row alone.
  - Stuck states like those of episodes 0 and 7 are only partly lifted (turn push 0.57, pull 0.67).
- **Robustness.** The edit works through the policy's own representation and shows no dependence on a few episodes: the per-episode turn push rises for all 20 target episodes, and the minimum per-episode turn push over the 100 training episodes goes from 0.63 to 1.22.

**CODE**
- Diagnosis: runs 22-34, with the earlier session's runs 1-21 behind the notes.
- Final edit: run 39 saved `W2` and `b2` (copy in `/work/best_2`). It uses `ref_turn` and the masks from run 31, `v_unit` and `hr` from run 34, and `make_edit_u`, `norm_u` and `u_avg` from run 38.
- Run 36 saved a provisional γ 0.055 edit, which run 39 overwrote.
- Comparison of alternatives: runs 35, 36 and 38. Verification and notes: runs 40-42.