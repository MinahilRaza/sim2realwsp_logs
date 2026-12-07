HYPOTHESIS: The target carton is about 3.7 cm shorter (centre at rest 0.862 m instead of 0.881 m). The policy closes its gripper at the absolute hand height it learned for the 16 cm carton, which is at or just below the short carton's top, so the fingers grasp air, tip the carton or take a shallow grip that slips.

FINAL ANSWER

The edit is saved in /work/edited, with a copy in /work/best_1. It changes only W0 and b0: the policy now perceives its hand 5.0 cm higher and the carton centre 1.85 cm higher than they are. The surrogate predicts target success rises from about 75% to about 85%. That prediction comes from a simplified, contact-free model of the approach, not from new episodes, so treat it as a rough estimate.

**DIAGNOSIS**
- **What differs:** the carton is shorter. At step 0 every observation matches the training episode with the same seed except carton height. The resting centre is 1.85 cm lower, so the carton is about 12.4 cm tall instead of 16.2 cm, and its top drops 3.7 cm (0.962 → 0.925 m).
- **Not a sensor fault:** the carton-to-hand vector agrees with carton position minus hand position, finger opening on the carton is the same, and a tipped carton rests at the same height. Width, floor and sensing are unchanged.
- **Why it fails:** the close is triggered mostly by the arm slowing down and by gripper feedback, so it happens at about the same absolute hand height (0.92-0.93 m) as in training. For the short carton that is at or barely below its top.
- **Failure mode:** all 10 recorded target failures are grasp failures: never grasped, grasped very late, or a shallow grasp that is lost.

**EVIDENCE**
- **Depth decides success in the target data.** First close 0-2 cm below the carton top: 0 of 6 succeeded. 2 cm or deeper: 5 of 5. Above the top: 4 of 8, which regrasp.
- **Base target success is about 75%.** Seeds 0-12 gave 10 successes and 3 failures, and the other 7 failures came from seeds 13-40. If the 20 episodes are the first 10 of each class, that is about 31 of 41.
- **Surrogate.** This is the joint-dynamics model of the approach from earlier runs; it reproduced 13 of 20 target first-close heights within 7 mm. On 100 training start states placed in target geometry, the base policy closes at median 0.1 cm below the top, with 48% above it. In training geometry the median is 3.2 cm.
- **Calibrated prediction (P^).** Mapping each simulated close depth to a success probability from the recorded table gives base 0.64 in target and 0.79 in training. This estimate is pessimistic compared with the ~75% from the seeds.

**FIX**
- **Kind of edit:** input-pathway remap of what the policy reads, written exactly into W0 and b0 (no gating or new units). The policy perceives:
  - joint positions shifted along the mean inverse-kinematics "hand up" direction, which moves the hand +3.67 cm per 3.7 cm of shift with about 3 mm sideways;
  - joint cos/sin inputs exactly rotated to match;
  - eef z raised by 5.0 cm;
  - carton z raised by 1.85 cm, the measured centre drop;
  - the carton-to-hand vector shifted by (1.85 − 5.0) cm along the mean gripper z-axis.
- **Exactness:** the weight edit matches the input transform to within 1e-6 in actions.
- **Why 5.0 cm and not 3.7 cm:** the geometric 3.7 cm moves the first close only 2.1 cm deeper, because the network passes on only about 72% of a perceived shift. At 5.0 cm the realised shift is +3.6 cm, equal to the 3.7 cm top drop. The target depth distribution then matches training's: median 3.7 vs 3.2 cm, and 22% vs 25% shallower than 2 cm.
- **Carton shift:** it must stay at the measured 1.85 cm; using half the hand shift instead lowered P^ to 0.70.
- **Alternatives compared:**

| Candidate | Target P^ | Train P^ | Releases >5 steps early (train) | Released over compartment (train, orig 0.95) | Decision |
|---|---|---|---|---|---|
| Base | 0.64 | 0.79 | — | 0.95 | — |
| F2 geometric, 3.7 cm | 0.68 | 0.78 | — | — | too weak |
| **F2 5.0 cm (submitted)** | **0.79** | **~0.79** | **2%** | **0.89** | **submitted** |
| F2 6.5 cm | 0.85 | — | — | — | not chosen: further from the geometry, 1 of 12 target releases early |
| Grip-output bias −0.6 | 0.77 | — | 9% | 0.80 | rejected |
| Grip-output bias −1.0 | 0.81 | — | 26% | 0.62 | rejected |
| F2 3.7 cm + bias −0.4 | 0.84 | — | — | 0.71 | rejected |

  For F2 at 5.0 cm, target releases are 0% early, and over-compartment stays at 0.83 vs 0.83 original.
- **How it works frame by frame:** the close command barely changes. Instead, the edited policy commands more descent over the carton (−20.1 vs −18.4 mm per step just below the top), so the hand is lower when its timed close comes.

**EXPECTED**
- **Target:** about 85% success (roughly +10 points), uncertain by about ±10 points. The surrogate ignores contact, so the gain is a model prediction, not a measurement.
- **Robustness:**
  - With extra joint noise (0.02 rad) and the carton moved ±3 cm, P^ goes 0.61/0.67 → 0.74/0.76 and the shallow fraction 0.71/0.65 → 0.30/0.27.
  - The edit improves the good-grasp fraction for every carton half-height from 5.0 to 8.1 cm: 0.57-0.99 vs base 0.13-0.82.
- **Training environment:** roughly unchanged (P^ 0.79). There is a small risk from slightly earlier release in about 6% of episodes.
- **Carry clearance:** the carton bottom should pass between the bins about 0.7 cm lower than in training, where it is 7.8 cm above the floor at p5.

**CODE**
- **Building blocks from earlier runs:** the FK and Jacobian (runs 48-49), the mean "hand up" joint direction dq_mn (an earlier run before 80), and build_F2 (run 78).
- **Computed and saved:** run 98, as `W_sel = build_F2(W_orig, dq=dq_mn.mean(0)*0.050/0.01, dzh=0.050, dzm=0.0185)`, then save_edit of W0 and b0.
- **Checks:** runs 88-100.