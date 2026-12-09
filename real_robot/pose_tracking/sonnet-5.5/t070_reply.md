HYPOTHESIS: The real arm responds about 50 ms later than the training arm around 4 Hz, which turns the policy's velocity feedback (arm joint and fingertip velocity inputs) from damping into a sustained 4.2 Hz oscillation.

FINAL ANSWER

The edited weights are in /work/edited (W0 and b0 only), with a copy in /work/best_1. In my offline models they stop the oscillation. I could not run them on the robot, so every success figure for the edit is a model prediction.

**DIAGNOSIS**

- **What differs:** the controller sends the arm command only every 5th loop step (about every 109 ms). It sends the reference predicted 0.2 s ahead, as a 0.2 s joint trajectory. Loop steps that send take 29 ms instead of 20 ms. In training, the joints followed the reference closely after a 40 ms delay.
- **Why it fails:** at 4 Hz, action-to-joint lag is roughly 200 ms on the robot against 150 ms in training. The policy's velocity feedback then excites the motion instead of damping it, mainly in the elbow and wrist.
- **Second problem:** the policy also aims imprecisely when the body is frozen. The fingertip settles high (about 4 cm on the four target goals), and goal 0 stops about 7.5 cm short even in training. This error goes with the body pitch and height the policy commands but never gets.

**EVIDENCE**

- **Oscillation:** all 20 target rollouts failed. On goals 1–3 late fingertip speed averaged about 0.2–0.37 m/s with peaks near 1 m/s, against about 0.04 m/s in training. Goal 0 failed mainly on distance.
- **No observation fault:** mean settled errors match training to within about 1 cm. Joint states were fresh, and reported velocities matched differentiated positions.
- **Where it comes from in the network:** letting only `arm_qd` or only `tip_vel` oscillate reproduces much of the action ripple. Joint positions and errors alone produce very little.
- **Offline models:** I call these surrogates. Each is a closed loop of the policy, the wrapper logic rewritten from your code, and an arm response fitted to the logs.
  - The training surrogate gives 93/100 successes against 94 recorded, with 97% per-rollout agreement.
  - The target surrogate gives 0/20 at 4.4–4.6 Hz. It rings harder than the robot, especially on goals 0 and 1.
- **Static error:** its vertical part correlates with commanded body pitch (r = −0.78 on new goals, −0.92 on recorded training data).

**FIX**

All changes are to how the first layer reads its inputs. No units are repurposed and there is no gating.

1. **Velocity (the cause):** the network now reads the mean of `arm_qd` and `tip_vel` over its 6 history frames, at half strength. With zero velocity, actions are exactly unchanged.
2. **Position error:** the `err5` weights are multiplied by 1.3.
3. **Aim:** the network reads the goal shifted to z' = z − 0.03·x and x' = x + 0.02·(x − 0.8), in metres, applied consistently to `target_b` and `err5`.

What each step adds, on 150 chained new goals in the target surrogate:

| Weights | Successes out of 150 |
|---|---|
| Original | 12 |
| + velocity change | 134 |
| + error gain | 145 |
| + aim pitch (z shift) | 150 |
| + reach stretch (x shift, saved) | 150 |
| Saved version without the velocity change | 27 |

Alternatives for the oscillation, on the target surrogate with the 100 training starts and goals (original: 2/100):

| Alternative | Successes out of 100 |
|---|---|
| Velocity weights ×0.75 / ×0.5 / ×0.25 / ×0 | 16 / 72 / 96 / 96 |
| Velocity averaged over 6 frames | 96 |
| Predicting positions ahead by 30–100 ms | 1–3 |
| Averaging the action history | 6 |
| Removing only `arm_qd` / only `tip_vel` | 15 / 52 |

- **Why average and halve:** it was the steadiest under stress. Plain ×0.25 dropped to 48/100 with a faster arm trajectory.
- **Error gain limit:** gross misses (over 15 cm) start at 1.4, reach 6 in 100 far goals at 1.5, and none occurred at 1.3.
- **Rejected for aim:** feeding the body-command history the real nominal body values made accuracy much worse. A correction proportional to the body command worked, but did slightly worse than a constant lower aim and added a feedback loop through the body outputs.

**EXPECTED**

Predictions for the submitted weights:

| Test | Target surrogate, edited | Original policy in training surrogate |
|---|---|---|
| Four target goals, 20 recorded starts | 20/20 | – |
| 200 new goals | 194 | 151 |
| 100 goals beyond 0.9 m reach | 74 | 11 |
| Power-on pose, 104 goals | 101 | 81 |

- **Robustness:** the 100 training starts give 97–98 successes with 15 ms less to 150 ms more dead time. The same holds for other trajectory durations, loop rates and send rates, 5× noise, and no hold gate.
- **Joint friction:** this is the main risk. With added friction, success on the 100 starts falls to 95 and 91, and on the 20 target starts to 17 and 15. All the losses on the target starts are goal 0.
- **My estimate on the robot:** about 80–95% overall. Goals 1–3 are likely to succeed. Goal 0 is near full reach with about 1 cm margin, and I would put it at roughly 50–70%. These are judgement calls, not measurements.

Caveats before you rely on this:

- **Surrogates and the rules:** no physics simulator or simulation library was used, but these closed-loop data models did drive my choice of strengths. Please judge whether that fits your rule against simulators.
- **How strengths were chosen:** I compared a few dozen hand-picked variants and chose by judgement. No optimizer or fitting touched the policy weights; fitting was used only for models of the data and inverse kinematics.
- **Aim shift:** its constants are the weakest-justified part. They are calibrations from static-error statistics, and the x stretch was partly motivated by goal 0. The one-step check did not show the expected forward shift for far goals (it moved about 0.4 cm backward), so that benefit rests on the surrogate alone.
- **Contact:** I checked it only with an approximate body box. Deep approaches were no more frequent than with the original in chained goals, and rare (1–2 per 100–200) elsewhere. Watch the first moves where the arm swings from back-right across the front corner of the body.
- **Controller:** sending the arm command every step with a short trajectory would probably remove most of the extra lag at its source. I have not tested that, and these weights do not depend on it.

**CODE**

- **Loading the original weights:** runs 13 and 18.
- **Edit functions:** velocity in runs 37 and 39, error gain in run 41, aim in runs 57 and 58, combined builder in run 59.
- **Saving:** run 62 saved a float32-rounded version. Run 66 re-saved in float64, bit-identical to the rebuild; this is the submitted edit.
- **Verification:** offline checks on recorded data are in run 61 (4 Hz action ripple down 40–75% per arm joint). The stress tests on the submitted weights are in run 67.