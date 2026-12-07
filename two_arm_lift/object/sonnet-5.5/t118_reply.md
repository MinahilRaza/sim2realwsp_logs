HYPOTHESIS: The target pot is scaled up about 1.2×, so its handle bars sit 2.8 cm higher and 1.4 cm farther out. The policy has no height feedback relative to the handle, so its fixed approach brings the gripper down about 5 cm inside the bar. A finger lands on the bar top (or the rim) and the policy pushes down harder than outward, so the arm stays stuck. It also holds the pot about 2.8 cm lower than in training, close to the 10 cm success threshold.

FINAL ANSWER

I edited the weights to add a target-only stall-recovery drive and a hold-height raise (candidate E6). I could not measure success; the effects below are predicted from forward passes on recorded states and a contact-free closed-loop model. The stall recovery depends on contact physics I could not test, so it is uncertain.

**DIAGNOSIS**
- **What changed:** the pot is scaled about 1.2×: body 16.8 cm instead of 14 cm, same handles. The handle bars are 2.8 cm higher (z 0.958 vs 0.93) and 1.4 cm farther out (handle separation 33.8 vs 31.0 cm).
- **Why the approach fails:** the approach is a saturated feedforward motion (joint1 pre-clip about +3), driven mostly by the joint-velocity inputs. Measured relative to the bar, the training path runs along a 45° line from 8.1 cm above and 7.2 cm inside the bar. The target starts only 4.9 cm above (8.1 cm inside), and the gripper moves at the same speeds. It therefore reaches bar height while still about 5 cm inside the bar:
  - the outer finger rests on the bar top, or the inner finger on the rim;
  - the policy keeps pushing down (-22/-18 mm/step) harder than outward (+15/+7), so friction holds the gripper in place;
  - its gripper command depends only on height, so it never closes.
- **Second problem:** the policy holds its arms at the same absolute height as in training. With the bar 2.8 cm higher on the pot, the pot ends up 2.8 cm lower (12.4 cm vs 15.3 cm above the table).

**EVIDENCE**
- **Failure split:** 9 of the 10 target failures never lift the pot (approach or stall). One lifts it but ends at 9.7 cm (seed 11), and several successes hold at only 10.4-12 cm.
- **Stalls:** stuck grippers sit 1.7-2.0 cm above the handle and about 4.7 cm inside it.
- **Why small corrections failed:** an earlier test that seemed to show them working was wrong, because it added the correction after the actions were clipped to [-1, 1]. Added before clipping, a correction of size 1-2 barely changes the approach because the main joints are saturated. Size 3 or more makes the gripper hover above the handle in the model.

**FIX**
Repurposed units are replaced by new ones; their old contribution is replaced by its average value (cumulative cost 0.03 on a phase-stratified test set). All new gates switch on only when a pot-size cue is present: mean handle height minus pot-centre height, minus 6 cm. The cue is about 0 in training and +1.4 cm in the target, and does not depend on pot rotation.
- **(1) Hold raise:** h0#7 reads the cue and h1#150 relays it, adding a constant upward joint bias. This raises the hold by 2.0/2.2 cm. It is a hand-built additive bias, but it acts as a corrected height set-point.
- **(2) Stall recovery:**
  - Two h0 units per robot (124/20 for robot0, 223/41 for robot1) form a height window 1-3.5 cm above the handle. The upper edge is soft so the drive fades toward the top.
  - The lower-edge unit also requires the pot to be on the table, using pot bottom = 2·pot_z − mean handle z − 0.81. This formula holds for any pot size (error 0.04 cm).
  - h1 units 71 and 224 combine window, pot-on-table and cue.
  - When the gate is on, W2 adds an upward joint direction (shoulder back plus elbow) computed from the Jacobian at the stalled poses, scaled 1.5 for robot0 and 1.2 for robot1. The scale is set to cancel the downward push in stalls.
  
  This is the fallback kind of edit: a gated controller in repurposed units. I used it because the network has no height-relative-to-handle signal anywhere that I could rescale.
- **Alternatives compared:**

  | Candidate | Stall push z / out (mm/step) | Hold raise | Training action change |
  |---|---|---|---|
  | B: hold drive only | -20 / +18 | +2.1 cm | 0.011 |
  | C: perception edit + 0.75·B | -21 / +21 | +2.4 cm | 0.015 |
  | F: perception edit + window drive | -8.7 / +21.6 | only +0.9 / +1.3 cm | 0.030 |
  | E4: window with hard upper edge | similar to E6 | +2.0 / +2.2 cm | 0.028 |
  | E5: window up to 4.5 cm | similar to E4 | +2.0 / +2.2 cm | 0.028 |
  | E7: shoulder-only drive | robot1 loses its outward push | — | — |
  | **E6 (submitted)** | robot0 -8.2 / +20.4, robot1 +1.8 / +9.2 | +2.0 / +2.2 cm | 0.027 |

  E4 and E5 can trap a correctly aligned gripper hovering above the bar (upward command up to +5 mm/step; E5 hovered in 1 of 20 modelled episodes), so I rejected them. F raises the hold too little.

**EXPECTED**
- **Training environment:** the gates are 0.000 in every training state. Actions change by a mean of 0.027 (0.039 in the grasp phase), only from replacing the repurposed units, so I expect training success near 85%, perhaps a few points lower.
- **Target, hold:** about +2 cm, which should rescue lifts that end just below 10 cm (like seed 11). I'm fairly confident of this part.
- **Target, stalls:** the gate is on in 96%/89% of stall states and off while lifted, held or just before a grasp.
  - In stalls it turns the push from mostly down into mostly outward, so the finger should slide off the bar.
  - Correctly aligned grippers still descend at every height, so they cannot get stuck hovering.
  - It still works when the drive is ±25% off its set strength.
  - It does not cover grippers that dropped inside the handle loop (seed 3) or settled more than 3 cm above the handle.

  Whether the sliding actually happens cannot be tested here.
- **Overall:** I'd guess an improvement of +5 to +20 points over the original target success rate, with low-to-moderate confidence. Everything is computed from pot geometry relative to the handle, so it should still work for other pot positions, rotations and arm noise, and degrade smoothly for intermediate pot sizes.

**CODE**
The submitted edit was built in runs 92 (Jacobian helper), 94 (stall detector), 95 (reference states for unit means), 98 (upward joint direction), 103 (per-robot drive vectors) and 105 (window units and hold drive B on h0#7/h1#150). Run 112 added the soft upper edge to produce E6, and run 115 saved it. Earlier-defined helpers (`edit_drive`, the upward direction Jz, the cue constants) come from runs before 80. Run 117 confirmed that /work/edited equals E6; a copy is in /work/best_2.