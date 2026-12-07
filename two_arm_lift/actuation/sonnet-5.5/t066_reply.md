HYPOTHESIS: In the target environment, robot0's joint impedance controller has about half the damping (zeta ≈ 0.52 instead of ≈ 1.03 on joints 0–3 and 5; the wrist joints lose less), and robot1 is unchanged. Robot0's saturated reach commands therefore drive it about 1.8× faster, so it overshoots and pushes the pot, the grasps fail, and robot1 misses as the pot moves. In the hold, the doubled low‑frequency gain makes a slow joint‑1 oscillation that drops the pot.

FINAL ANSWER

**DIAGNOSIS.** Only robot0's joint‑space controller differs: its damping is about halved. Robot1's dynamics and the grippers are the same as in training. Two things go wrong.

1. **Reach.** The policy saturates robot0's commands during the reach (joint 1 pre‑clip ≈ 3 in 99 % of reach steps, joint 5 above 1 in 83 %). In training the clip held joint speed to about 0.155 rad/s. In the target the same saturated command gives about 0.29 rad/s. Robot0 overshoots its handle by about 2 cm, tilts or pushes the pot, closes on nothing, and robot1 then misses its moving handle.
2. **Hold.** The gain from action to joint speed is 1.84× the training value at low frequency. The policy's slow regulation loop on joint 1 (and joint 3) oscillates at 0.29 Hz, so contact is lost and the pot drops (target episodes 8, 15, 18).

**EVIDENCE.**
- **Damping fit (runs 45–46).** I fitted next velocity against velocity and action per joint, on free‑motion steps 0–15.
  - Robot1 matches training on every joint.
  - Robot0 zeta: 1.02 / 1.01 / 1.07 / 1.05 / 1.30 / 1.04 / 1.45 in training against 0.52 / 0.51 / 0.59 / 0.53 / 0.94 / 0.52 / 1.11 in the target.
  - From these fits, the correction that restores the training response is a ≈ 0.85·a − 1.9·v for joints 0–3 and 5.
- **Dynamics model.** Replaying the recorded target actions open‑loop with zeta = 0.525 tracks robot0's gripper to 2.5 mm at step 8, against 15.7 mm with zeta = 1.05.
- **Hold spectra (run 55).** The 6.9 Hz chatter in training holds is unchanged in the target. The target adds a 0.29 Hz component on joint 1 (power 86 vs 6) and on joint 3 (13 vs 3.6).
- **Failure split.** Failed target episodes split into reach/grasp failures (0, 5, 19 never grasp with robot0; 7, 9, 10 never grasp with robot1) and drops after lifting (8, 15, 18). Episode 14 also fails in training.

**FIX (G1, saved in run 63; construction verified identical to the earlier saved edit).** The edit has two kinds of change.

1. **How strongly the policy acts (row rescale for a physical reason).** Robot0's W2/b2 rows are scaled by 0.851, and joint 1 by 0.5.
2. **Lost damping put back into the policy (override‑type relay, used because the architecture has no direct path from input to output).**
   - Seven layer‑0 units (7, 20, 230, 17, 221, 223, 88) now carry robot0's joint velocities in tanh's linear range.
   - Seven layer‑1 units (150, 107, 155, 71, 76, 166, 70) relay them to robot0's outputs as −1.93·v.
   - Layer‑0 unit 101 adds a speed limiter on joint 1, −12·(v − 0.154·tanh(v/0.154)). It brakes only above about the training top speed and stands in for the clip limit that linear damping inside the clip cannot provide.
   - The 15 repurposed units' average contributions were folded into the biases.

   The damping term is what the controller lost, so this is a physically justified compensation rather than a learned behaviour, but it does use repurposed units.

**Alternatives compared** (reach model with per‑joint dynamics; robot0 deviation from the training trajectory at steps 20 / 39):

| Fix | Target env (mm) | Training env (mm) |
|---|---|---|
| Original | 73 / 78 | 0 / 0 |
| Row scaling only, s = 0.55 | 56 / 51 | 22 / 20 |
| Velocity‑input rescale | 81 / 67 | 8 / 10 |
| Linear damping only | 59 / 53 | 15 / 15 |
| Linear damping, joint 1 scaled 0.28 | 10 / 27 | 31 / 55 |
| **G1 (submitted weights)** | **9 / 20** | **20 / 31** |

Also tested and not adopted:
- per‑joint wrist gains (no change);
- a joint‑5 speed limiter (18.5 vs 19.0 mm, at the cost of one more unit);
- reach‑selective down‑weighting of joint‑1 units (the drive is spread over many units);
- joint‑1 scale 0.6–0.85 (worse reach; hold gain 0.68–0.92 instead of 0.57).

**Offline checks on recorded target states (runs 61, 64).**
- One‑step mismatch to the training‑intended motion on failed episodes falls in the reach from 31.7 to 22.7 mrad/s. In lift and hold it stays about the same (15.2 and 11.6 vs 17.1 and 11.3) because of the relay side effect.
- The edited action brakes against speed on every robot0 joint (correlation −0.6 to −0.9).
- Where joint 1 over‑speeds, its action changes from +0.90 to −0.78.

**Side effects.**
- The relays shift actions by about 0.037 on average, including robot1's, against the policy's own step‑to‑step change of about 0.55.
- The grippers' open/close decisions are essentially unchanged.

**EXPECTED.** Target success should rise well above the original's, with the gain coming mainly from removing reach overshoot and stabilising joint 1 in the hold. Without a contact model I cannot measure success; my rough estimate is 60–80 % against an original that is clearly lower, with low confidence in the exact number.

The fix holds up if the damping differs from my estimate. Across target zetas of 0.42–0.78, the model reach deviation stays at 18–22 mm (original 33–104 mm), the joint‑1 hold gain stays at 0.46–0.64, and the controller stays stable (worst pole −0.73).

In the training environment robot0 becomes overdamped and sluggish (deviation 32 mm, joint‑1 hold gain 0.38). I expect training success to drop somewhat.

Remaining weaknesses:
- the relay side effect on all outputs;
- joint 1 slower than in training during lift and hold;
- no contact modelling, so grasp and hold effects are inferred rather than measured.

**CODE.** The submitted edit was computed and saved by run 63 (`build_G1(sel0, sel1)`, then `save_edit` of all six tensors). It reproduces exactly the G1 edit from the earlier session that defined build_G1, sel0/sel1 and the unit means. Supporting analysis is in runs 45–62 and 64.