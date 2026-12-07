HYPOTHESIS: In the target environment the arm's joint actuation is weaker and delayed (the same command gives about 1/1.54 of the training joint motion, roughly two steps late), so the handle-turning push from joint 1 is backed off by the policy's posture schedule before the latch releases at about 1.2 rad, and the handle stalls at 1.0-1.16 rad.

FINAL ANSWER

**DIAGNOSIS**

The target environment has weaker and delayed joint actuation: the same task and observations, but each command produces about 65% of the training joint response, about two control steps late. I modelled it as a joint controller with kp of roughly 30-33 instead of 50 plus a 2-step action delay. That is an inference from the rollouts, not something I could measure directly.

The policy fails in the handle-turn phase, in three steps:

- **The loaded joints fall behind.** Joints 2 and 3 are already at full command during the turn and now deliver less force, so joint 1 must travel about 0.1 rad further to reach the same handle angle. The effect is largest for the more rotated doors.
- **The policy backs off too early.** The joint-1 command is a schedule on arm posture (joints 0, 1, 2) that ignores handle and hinge angle. It ramps down at about -3.85 per rad of joint-1 travel, from saturated at 0.70 rad to about zero at 1.0 rad.
- **The handle stalls just short of release.** The handle only advances while the joint-1 command exceeds about 0.45 of full scale. In the failing episodes the command drops below that at 1.03-1.16 rad of handle angle, and the latch releases at about 1.2 rad. The arm then drifts (joint 1 creeps to 1.13-1.17 rad) with the door still latched.

The delay also destabilises the fast velocity-feedback loops, mainly the wrist joints 4 and 6, which oscillate with a period of 7-9 steps instead of the 2-step chatter seen in training.

One further failure type is not specific to the target: in about 5-6% of episodes in both environments the hand ends up beside the lever during the approach. The edit does not address it.

**EVIDENCE**

- **Success counts.** Training is 94/100 (18/20 on the matched episodes); the target is 11/20. Target successes open the door 70-130 steps later than their matched training episodes.
- **Failure types.** Eight of the nine target failures (episodes 2, 4, 5, 11, 12, 13, 14, 15) are handle stalls at 1.03-1.16 rad with the hinge at 0.035-0.061 rad. Episode 9 is the approach failure, and it fails in training too.
- **Weaker actuation.** The identified joint response per unit command is 1.539 times larger in training than in the target. At full joint-1 command the handle turns at 0.26-0.46 rad/s in training, 0.14-0.29 rad/s in target successes and 0.11-0.12 rad/s in the stall placements.
- **Stall law.** In the stall episodes the handle rate equals 0.2 × (a1 − 0.45) rad/s to within about 0.01 rad/s, across handle angles 0.8-1.15 rad and command levels 0.55-0.99. This was checked on data not used for calibration.
- **No extra load near release.** In target successes the full-push handle rate rises from 0.14-0.17 to 0.24-0.29 rad/s between 1.10 and 1.20 rad, so the stall is caused by the command back-off, not by a force limit.
- **Where the push ends.** Target successes cross 1.2 rad with joint 1 at or below 0.81 rad, while the command is still saturated. The failing placements reach only 0.91-1.00 rad of handle angle when joint 1 is at 0.70 rad.
- **Which joints matter.** One-step identification of the handle response gives joint 1 positive in every phase and fold (+0.94 to +1.03 in over-travelled states) and joint 0 negative (-0.31 to -1.11). That is why scaling up all arm rows, or rows 0-3, was partly counterproductive.

**FIX**

This is a rescaling of selected rows and input columns for a physical reason. It is not a gated override, and W1 and b1 are untouched.

- **W2 and b2, row 1 (joint-1 command) × 3.0.** The policy's own posture schedule keeps its zero crossing but stays saturated about 0.17 rad of joint-1 travel longer, which is the measured handle deficit divided by 0.96 rad of handle per rad of joint 1. On recorded stall states the command becomes +0.69 instead of +0.23 at joint 1 = 0.89 rad.
- **W0 column 43 (joint 1 acceleration reading) × 1/3, with b0 correction.** This keeps joint 1's own acceleration-feedback loop gain unchanged, which removes the stability cost of the stronger row in my linearised loop model for both environments.
- **W0 columns 39 and 41 (velocity readings of wrist joints 4 and 6) × 0.65, with b0 correction.** This cuts the delay-induced oscillation in the loop model: the fraction of states with an unstable fast mode falls from 12-28% to 0-3%.

The b0 corrections make each reading scale about zero raw velocity or acceleration instead of about the normalisation mean.

Alternatives compared:

| Alternative | Result | Decision |
|---|---|---|
| All 7 arm rows × 5/3 | Fast loop mode unstable in 82-96% of states | Rejected |
| 0.1 s position look-ahead through the velocity columns | Fast mode worse (50-65%) | Rejected |
| Rows 0-3 × 1.539 plus wrist reading | Row 0 works against the turn | Superseded |
| Row 1 × 2.5 plus wrist reading | Predicted mean final handle angle 1.207 rad, 5 of 8 stalls converted | Superseded |
| Row 1 × 3 plus both reading changes | Predicted mean final handle angle 1.221 rad, 6 of 8 converted | Submitted |
| Row 1 × 3.5 or × 4 | About +0.01 rad more handle angle, with hold-phase stability becoming marginal | Rejected |
| Scaling row 2, or all velocity readings | Slow mode appears, or the opposing joint commands rise | Rejected |

**EXPECTED**

I expect target success of about 0.80-0.85, up from the observed 0.55. None of this could be run in a simulator; it rests on forward passes over recorded states and two models fitted to the data.

- **Stall conversions.** The model predicts 6 of the 8 stall cases cross 1.2 rad, at 1.21-1.31 rad. The two most rotated doors (episodes 5 and 14, roughly 6% of placements) are predicted at about 1.15 rad and remain doubtful.
- **Margin is thin.** Four of the six conversions land at 1.21-1.24 rad. If the stall threshold were 0.1 higher only 2 of 8 would convert; if 0.1 lower, all 8 would. The rising handle rate near release suggests the model errs on the conservative side.
- **Door opening afterwards.** The opening drive stays clearly positive (1.19-1.64 against 1.24-1.62 originally), including in over-travelled late-release states (1.39-2.07).
- **Side effects.** Outside joint 1, arm commands change by 0.00-0.07 on average on all recorded states; the exception is the wrist command a4, which changes by 0.11-0.15 during the approach. Gripper sign flips are at most 3%.
- **Loop stability.** The loop model stays stable for kp of about 30-35.
- **Not fixed.** The 5-6% approach failures remain. The edit makes joint 1 descend about 15% faster in the near approach, and I could not determine whether that helps or hurts them.
- **Training environment.** I expect it to stay somewhat below its 94%; the hold phase is predicted stable, but the joint-1 command carries about three times more step-to-step jitter.

**CODE**

Run 88 recomputes the submitted edit from the original weights in one self-contained block and saves it. It is identical to the edit first saved in run 76 (`/work/best_3`), which was developed in runs 68 and 74-76 with the wrist-reading change from run 39. Run 81 verified the diff against the original, and runs 80, 86 and 87 are the final checks.