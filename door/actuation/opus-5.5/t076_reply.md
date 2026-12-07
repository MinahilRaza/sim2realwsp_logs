HYPOTHESIS: The target arm's joint servo is about half as stiff (kp about 25 instead of 50) and actions arrive about 2 steps late. While turning the handle, the hand's orientation therefore runs ahead of the handle, and the policy, which judges turning progress from hand orientation, starts pulling before the latch has released.

FINAL ANSWER

The submitted edit changes only W0 and b0, in the orientation, handle-angle and hinge-angle inputs. I could not run any episodes, so every effect below is predicted from forward passes on the recorded data, not measured.

**DIAGNOSIS**

- **Two changes in the target environment.** Fitting the recorded motion gives a servo stiffness of about 25 instead of about 45–50 (still critically damped) and about 2 control steps of action latency. Joints therefore move at about 0.71 times training speed in free motion, and a saturated action gives half the holding torque.
- **The turn becomes force-limited.** The shoulder (joint 1), which provides most of the push on the lever, is already at its action limit. The push along the lever drops to about 0.49 against 0.82 in training, and the handle turns at 0.50–0.64 times training rate.
- **The hand orientation runs ahead.** The arm still moves along its usual path at about 0.75 times training speed. The hand stays at the same point on the lever, but its orientation and elbow posture, which the contact does not constrain, run ahead of the handle angle.
- **The policy misreads this as turn completion.** It judges turning progress largely from hand orientation along one direction (called Dq here). When that runs about 0.4 rad ahead, its internal phase units move toward "pull". The shoulder command a1 falls from +1 toward 0 at handle 1.02–1.13 rad, just before the latch releases at about 1.13. The handle then stalls at 1.03–1.16 for the rest of the episode.
- **Coverage.** This explains 8 of the 9 target failures. Episode 9 fails to reach the handle in both environments, so it is not caused by the target change.

**EVIDENCE**

- **Timing.** In every episode the door starts opening at handle 1.13–1.16. The 8 failing target episodes stop at 1.03–1.16 with the hinge at about 0.04.
- **Joint vs handle speed.** Between handle 0.5 and 0.9, joints move at 0.72–0.79 times training speed, while the handle turns at 0.64 (target successes) and 0.50 (target failures) times training rate.
- **Posture lead separates outcomes.** At handle 0.9 the lead is 0.13–0.21 rad in successes and 0.20–0.33 rad in failures. At the moment a1 starts dropping it is 0.36–0.49 rad.
- **Orientation lead separates outcomes.** Relative to the training relationship between Dq and door angle, failures lead by +0.79 to +1.52 and successes by −0.26 to +0.71.
- **Causal tests.** At the failure onsets, swapping in the matched training posture and orientation raises a1 from 0.57 to 0.94. Removing only the one-dimensional Dq component raises it to 0.83. Handle, gripper and hand-to-handle inputs barely change a1.
- **Independent case.** Training episode 11, a training failure, shows the same thing in extreme form: a Dq lead of +3.58 against 0.05 ± 0.28 for training successes, and a stall at handle 0.78.
- **The phase switch is spread out.** It is distributed over many second-layer units (the top 12 carry only 0.30 of the 0.37 change in a1), so I fixed it where the inputs are read.

**FIX**

This is an input-reading edit, not an override. For the single Dq direction in the hand-orientation inputs, every first-layer unit now reads the value implied by the door state instead of the hand's actual orientation. The door-state value comes from a data model fitted on training rollouts: Dq ≈ −1.64 + 2.3·handle angle + 2.3·hinge angle. Its error is ±0.25 during reach, where the coordinate barely varies.

The physical reason: with the softer servo, hand orientation no longer tracks handle progress, while the handle and hinge angles are measured directly. In training the two agree, so training behaviour is essentially unchanged. This is not a whole-tensor rescale. W1, W2 and the biases b1 and b2 are untouched.

I compared these alternatives (stability is the 90th-percentile mode size of a linearised closed-loop model of policy plus servo; below 1 is stable):

| Candidate | What it did | Verdict |
|---|---|---|
| Restore strength with output gain (√2 or 2 on arm joints, with or without halving velocity inputs) | Push only 0.52 vs 0.49 (shoulder already at its limit); speeds the free joints, which grows the lead; a1 tolerates less lead (0.88/0.69 at +0.4/+0.6 rad); gain 2 on all joints makes 75% of target turn states unstable | Rejected |
| Latency prediction from velocity | Makes the oscillation worse (0.96–1.09) | Rejected |
| Halving velocity and acceleration inputs | More stable (0.95), but shifts average actions by 0.27–0.39 and speeds joints 0 and 5 during the turn | Rejected |
| Halving acceleration input only | Negligible gain (0.984 to 0.971) | Not included |
| Also re-reading the lead in joint-position inputs | More margin, but that coordinate depends on door placement (error ±1.46 in reach) and side effects reach 0.10 | Not included |

**EXPECTED**

- **Recorded failure states.** a1 near the latch rises from 0.34–0.84 to 0.87–1.00. In stalled states it rises from −0.2 to +0.55.
- **Tolerance to larger leads.** With extra lead added, a1 stays at 0.94, 0.88 and 0.78 at +0.4, +0.6 and +0.8 rad, where the original falls to 0.66, 0.47 and 0.28.
- **Unchanged behaviour elsewhere.** Across all 100 training episodes, average action changes are 0.011–0.028 per phase and the a1-drop timing moves by at most 2 steps; target successes drop a1 only 2–6 steps later.
- **Stability.** The latency oscillation is unchanged (0.90/0.98), so the edit makes it no worse.
- **Built from halves.** Rebuilding the edit from disjoint halves of the data gives the same direction (cosine 1.000) and actions within 0.005.
- **Prediction.** Target success should rise from 55% (11/20) to roughly 75–85%, with the training environment staying at about 94%. Confidence is moderate. I cannot check offline whether the half-strength push then gets through the latch and pulls the door open in every placement, although target successes with leads up to about 0.4 rad do. Episode-9-type reach failures (about 5%) remain.
- **Limits to robustness.** The edit does not depend on particular episodes and covers placements that drift further than any recorded one. It does not add margin against the latency oscillation if the latency or stiffness were worse than identified.

**CODE**

The submitted edit is computed in runs 41, 43, 44, 48, 52, 56, 58 and 59 (data, failure onsets, Dq direction, door-state model, `make_R`) and saved in run 64. Run 70 verified it and refreshed the backup in /work/best_1. The diagnosis drew on runs 1–40 and 42–57; the alternatives and robustness checks are runs 49–51, 53–55 and 60–69.