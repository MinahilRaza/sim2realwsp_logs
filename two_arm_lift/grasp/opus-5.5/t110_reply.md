HYPOTHESIS: robot0's gripper in the target environment opens and closes about half as fast as in training (ramp rate 0.111 vs 0.211 per step), so its fingers reach the handle bar about 4-6 steps late while both arms and robot1 keep their trained schedule. The lift therefore starts before robot0's grasp has formed, and in some episodes robot0 loses or releases its handle.

FINAL ANSWER

I edited three weights so that the policy closes robot0's gripper earlier, before the grasp, by the amount the slower gripper needs. I expect only a modest gain in target success, a few points at most, because the original policy probably already succeeds about 87% of the time there.

**DIAGNOSIS**
- **What changed.** Only robot0's gripper is slower in the target environment. Matched episodes have identical observations at step 0. The first difference, at step 1, is only in robot0's finger position and velocity.
- **How the gripper behaves.** The gripper responds only to the sign of its command. A fitted ramp model gives robot0 a rate of 0.111 per step in target versus 0.211 in training. Robot1's gripper is unchanged (0.214 vs 0.213), and grip force is not reduced.
- **Why it fails.** The policy's lift and pull schedule depends mostly on the arm's state and only weakly on the fingers.
  - Each arm's lift is held back by the closing speed of its own fingers. In target, robot0's slow fingers look "done", so robot0 lifts on time.
  - Robot1 has already finished closing, so it lifts too.
  - Robot0's fingers are still at gaps of 0.03-0.05 when the arms move. The grip site then leaves the handle (seeds 53, 28) or the grasp forms off-centre and slips (65, 72, 73, 79, 56).
  - In 73 and 79 the slipped grasp closes to a gap of 0.008-0.02, which the policy reads as a missed grasp, so it commands robot0 to open and drops the pot.
- **Other failures.** Training-only failures (20, 36, 57, 78) are robot1 drops, not environment-related. Their success in target is most likely chaotic divergence.

**EVIDENCE**
- **Real timing, target minus training twin (median of 19 episodes):**
  - robot0 reaches gap < 0.042: +5 steps
  - robot1 closes: 0
  - robot0's arm starts lifting: −1
  - pot starts to rise: +3
- **The arms do not wait.** During robot0's closing window, the training arms drive down (−0.75 and −0.92 mm/step) while the target arms drive up (+0.87 and +0.78).
- **Gripper model checks.** On the target trajectories the model reproduces the real closure heights (correlation 0.98). Replaying the recorded commands, the real fingers are about 1 step slower than the model in both environments.
- **Contact delay.** I measured it per episode, using the gap at which each training twin first grasps (median 0.032) and that twin's real contact time. The original policy in the target is late by a median of +4 steps in the model, about +5 in reality.
- **Cost of closing too high.** In the real data of both environments, closing with the grip site more than 1.2 cm above the handle succeeds in only 2 of 7 episodes. So closing early is costly, and the anticipation must not overshoot.
- **Baseline.** The selected seeds look like the first 10 successes and the first 10 failures in seed order. If so, the original policy's target success is about 87.5% on seeds 0-79, the same as training. That leaves roughly 7-9 points of environment-caused robot0 failures to recover.

**FIX** (kept in /work/edited and /work/best_4)
- **The edit.** W2[7,31] −= 0.0802, W2[7,202] −= 0.0802, b2[7] += 0.1566. Only robot0's gripper output changes; arm actions and robot1 are exactly unchanged.
- **What it does.** It is an anticipation edit made from the policy's own phase units.
  - Units 202 and 31 are low when robot0 has not yet grasped and is near the handle, and high while holding.
  - The added term is calibrated with two medians: +0.30 at the median approach state just before closing, and 0 at the median hold state.
  - The hold-phase change is −0.0004 and flips no hold commands. Only 1.5% of retry states lose their open command.
- **How the amplitude was chosen.** 0.30 is the smallest of the hand-picked values (0.25, 0.30, 0.35, 0.40) that brings the median contact delay back to 0. It also gives the most episodes within ±2 steps.
- **Alternatives compared.** Columns: target-model contact delay (median / share within ±2 steps / share more than 5 steps early); high closes; training-gripper delay (median / high closes).

| Edit | Target contact delay | High closes | Training-gripper delay | Other side effects |
|---|---|---|---|---|
| Original | +4 / 0.13 / 0.06 | 0.03 | −2 / 0.04 | — |
| Constant bias +0.30 (no gate) | 0 / 0.58 / 0.15 | 0.07 | −6 / 0.25 | suppresses 4.8% of retry opens |
| Previous best: 202/31 gate + unit 17 | −2 / 0.47 / 0.25 | 0.12 | −8 / 0.34 | — |
| Speed gate (unit 238) | −2 / 0.42 / 0.22 | 0.09 | −7 / 0.30 | — |
| Finger velocity ×1.9 (perception fix) | +4 / 0.13 / 0.05 | 0.03 | −2 / 0.08 | arm actions change up to 0.85 (99th percentile) |
| **Submitted: 202/31 gate at 0.30** | 0 / 0.62 / 0.14 | 0.07 | −5 / 0.23 | suppresses 1.5% of retry opens |

- **Why the previous best was dropped.** Unit 17 turned out to encode the pot's yaw (correlation −0.92), not active approach. It added lead only for negative-yaw episodes, which did not need it, and did nothing against hovering, which happens only at positive yaw.
- **Why the perception fix was rejected.** Scaling finger velocity does not move gripper timing and perturbs both arms in all phases.

**EXPECTED**
- **Timing.** In the target, robot0 should reach the bar at about the training contact time, likely about 1 step late given the model bias. That is the safer side.
- **Robustness to gripper speed.** The median contact delay stays within −2 to +3 steps for ramp rates from 0.09 to 0.15. It is also about the same for both signs of pot yaw (0 and +2).
- **Target success.** I expect a modest gain of a few points over roughly 87%. Most environment-caused robot0 failures should be fixed, against about 4 extra points of closes made too high, mainly in episodes where the arm pauses about 2 cm above the handle. Confidence is moderate, because the closed-loop arm response cannot be simulated offline.
- **Training environment** (reported only). Success there will probably fall, because the faster gripper now closes about 5 steps early (23% high closes). That is the unavoidable cost of anticipating a slower gripper.

**CODE**
- The helpers come from earlier runs: the gated edit function and its calibration data (runs ≈55-65), the two-term builder (≈75-76), and the gripper model.
- Run 104 computed the submitted edit with `two_term(0.30, 17, 0)`, i.e. the 202/31 term only, and saved it.
- Runs 105-108 verified it; nothing was changed after run 104.