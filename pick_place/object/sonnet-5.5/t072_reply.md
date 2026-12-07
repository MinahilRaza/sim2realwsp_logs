HYPOTHESIS: The target carton is about 3.8 cm shorter (resting centre 0.862 m instead of 0.881 m, top about 0.924 m instead of 0.962 m), and the policy has no carton-height pathway. Its anticipatory gripper close and approach chatter therefore happen at training hand heights, which in the target lie within 2 cm of the carton top, so the fingers pinch the gable top or bump and slip.

FINAL ANSWER

**DIAGNOSIS.** The arm and all observations other than the carton's position match between the two environments. The only difference is the carton itself. Its centre rests 1.9–2.55 cm lower in every target episode and in both bins. Its resting height after tipping (0.838 m) and its held finger width (0.0439 m) are unchanged. So the floor and the carton's width are the same, and the target carton is about 3.8 cm shorter.

The policy grasps with a programme that ignores carton height. It descends, starts closing during the dive, and also reacts to contact through joint and finger velocities. Its fingers clamp at a fixed hand height, about 2.7 cm below the training carton top. In the target that same height is at or just below the new top, on the gable roof. There are two ways this fails:
- **Gable pinch:** the fingers close on the gable roof and the carton slips or is never properly gripped (finger width 0.01–0.03 m in the clearest cases).
- **Finger bump:** gripper chatter during the approach narrows the finger gap to about 6.2 cm. That is less than the carton's 7.1 cm diagonal, and in the target the fingers are already beside the carton when it happens. A finger bumps the carton, the learned contact reflex fires, and the policy closes and lifts too early.

**EVIDENCE.**
- **Clamp height decides success in both environments.** I measured s, the grip-site height above the carton top (top = 2·carton z − 0.80).
  - In training, clamps at s in (−3, −2.5] cm succeed 98% of the time (40 episodes). Clamps in (−2, −1] cm succeed 53% (15 episodes).
  - In the target, every first clamp at s ≤ −1.9 cm succeeded. Every first clamp from −1.3 to +0.3 cm failed.
- **Six target failures are caused by the environment.** Seeds 1, 4, 15, 25, 35 and 37 succeed in training but fail in the target, and all of them clamped high. Seeds 5, 24, 39 and 40 fail in both environments.
- **The original close timing falls in the gable zone.** Its close starts in the gable zone in 70% of target episodes, against 44% in training.
- **The network has no carton-height pathway to rescale.** Shifting the perceived carton height or hand height by 2–4 cm changed the gripper pre-activation by at most 0.1.
- **Seed 15 was a bump, not a decision.** Swapping inputs between steps 66 and 68 showed its early close-and-lift was driven only by joint velocity, joint acceleration and asymmetric finger velocity.
- **Inferred target success of the original policy** is about 76% (31 of seeds 0–40), against about 83% in training for the same seeds.

**FIX.** This is an override-type edit: a gate built into repurposed units. It is the fallback, because the network has no height signal that could be rescaled.
- Layer-0 unit 88 computes s and switches on while the hand is more than 2 cm above the carton top (sharp threshold, about 2.5 mm wide).
- Layer-0 unit 222 switches on when the carton is out of the start bin (y > 0).
- Layer-1 unit 82 combines them: it pushes the gripper output open by 8 only when the hand is above the threshold and the carton is still in the start bin.
- The average contributions of units 88, 222 and 82 over all recorded data were folded into the biases. No other weights were changed.
- Below the threshold, the policy's own close command and contact reflex decide when to close. The gate never commands a close.

The top formula (2·carton z − 0.80) holds for any carton height resting on the floor, and the 2 cm gable zone appears in both environments. I compared it with two alternatives:
- **Perception shift (feeding the network a corrected carton height):** almost no effect, since there is no height pathway.
- **Contact latch (WB, hold open until the learned reflex fires):**
  - In a continued-descent probe from each episode's original close point, it closed during free descent in only 47% of training and 30% of target episodes.
  - When it did close, 4% (training) and 15% (target) of those closes were in the gable zone.
  - It left 466 of 774 target gable-zone close commands in place.
- **Height gate (the submitted fix):**
  - It removes all 774 target and 1543 training pre-grasp closes above −1.5 cm, except 346 training commands in two episodes where the carton had already been pushed out of the start bin.
  - In the same probe it closed in 100% of training and target episodes, at a median s of −2.5 cm (training) and −2.4 cm (target), never in the gable zone.
- **Without the carton-y condition,** the gate flipped the gripper on 48% of after-placement steps, so I kept that condition.

**Side effects checked:**
- **Collateral arm change:** after-placement gripper flips are 0–0.1%. The folded units change arm actions by 0.012–0.023 on average, about 2% of the policy's own step-to-step action change (0.94).
- **Steady-open approach:**
  - Holding the fingers steady and open during the approach removes the chatter-driven finger-velocity signals, so the arm's intent changes there.
  - Steady-open approaches are normal in training: the quarter of training episodes with the least chatter succeed 84%, against 84–88% for the others.
- **No deadlock above the threshold:** if the hand stops there, the policy's learned cue is to rise and retry.
- **s0 is not on a knife edge:** at s0 = −1.5 cm closes come at −1.7 to −3.1 cm, and at −2.5 cm they come at −2.6 to −3.1 cm.

**EXPECTED.** Target success should rise from about 76% to about 85–90%. Most of the gain comes from the six seeds that fail only in the target; some shared gable-zone failures (seeds 5, 24, 40) may also be recovered. The uncertainty is roughly ±7 points: without a simulator I cannot check closed-loop effects such as retry timing or off-centre grasps. Training success should stay at about 85% or rise slightly, because training's own gable-zone failures are addressed too. Since the gate follows the measured carton top rather than a fixed height, it should keep working if carton height or initial conditions vary.

**CODE.** The builder and the gate are defined in run 52 (build_gate2b; s0 = −0.02, K = 8, units 88 and 222 → 82). They use the folded means from runs 50–51 and the normalisation constants from run 44. The edit was saved and verified in run 58, with the backup in /work/best_1 confirmed in run 71. Validation was done in runs 53–57 and 59–70.