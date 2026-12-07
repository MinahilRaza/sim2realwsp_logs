HYPOTHESIS: The target pot is about 20% larger and heavier, with a higher rim and handles further out. The policy's approach lands the open fingers on the rim inside the bar and presses down; the heavy pot does not slide, so the gripper parks there and never grasps. The policy's hold set point, tuned to the smaller pot, also leaves the pot only marginally above 10 cm.

FINAL ANSWER

**DIAGNOSIS**

The target pot is a scaled-up pot, and the arms start from the same home pose.
- **Geometry.** The pot centre rests at 0.884 m instead of 0.870 m, so the half-size is 8.4 cm instead of 7.0 cm. The handles sit 7.4 cm instead of 6.0 cm above the centre, which puts them 2.8 cm higher overall. Their horizontal radius is 16.9 cm instead of 15.5 cm, so they are 1.4 cm further out.
- **Weight.** The pot is also heavier. Where training pots slide out of a jam, the target pot does not move.
- **Start position.** Each gripper therefore starts only about 5.3 cm above its handle (8.1 cm in training) and further inside the pot.

The policy's descent is a largely feedforward, saturated shoulder (j2) drive, and it has no feedback on relative height while far from the handle. Its roughly straight path therefore reaches handle height about 5 cm inside the bar (1.6 cm in training). The open fingers land on the rim, which is about 2 cm above the handle centre.

At that point the policy keeps pushing down and laterally at full strength, so friction holds the gripper parked, open, for the rest of the episode. This is the main failure. On top of it, the policy's hold height is tuned to the smaller pot, so held target pots end only 10.4-15.4 cm up (training 12-18 cm), which is marginal against the 10 cm threshold.

**EVIDENCE**
- **Failure split.** 9 of the 10 recorded target failures never achieve a robot0 grasp, and robot1 also fails to grasp in 5 of them. Seed 11 grasped and lifted but ended at 9.7 cm.
- **Stall pattern.** In seeds 0, 3, 7, 9 and 10, open grippers sit at about (-4 to -6 cm out, +1.7 to +2.6 cm up) relative to the handle centre for 400+ steps, and the pot does not move.
- **Commands at the stall.** The policy still commands strong motion there: robot0 out +31 / up -25 mm per step of target offset, robot1 side -25 / up -13 mm.
- **Crossing position.** In the surrogate model, the gripper first comes within 2.5 cm of handle height at a median 5.1 cm inside the bar (training 1.6 cm). Only 11%/23% of target starts cross safely, versus 69%/53% in training.
- **Grasp versus stall height.** Real grasps sit at -2.4 to +1.2 cm relative to the handle centre (5th-95th percentile), while stalls sit at about +2 cm. That height difference is what lets a gate tell them apart.

**FIX** (submitted as WG5; it has two parts)

1. **E1: input-perception edit (policy-native), folded exactly into W0/b0.** The network perceives the gripper and handle heights 2.8 cm lower and the pot centre 1.4 cm lower. Its own joint angles are shifted consistently through shoulder/elbow/wrist rotations (j2/j4/j6) at the median pose, with an exact cos/sin rotation. The net effect is that the policy sees the training-size geometry, so its learned set points act at the correct real heights. This raises the hold command by +3.7/+7.6 mm/step (robot0/robot1).

2. **Rim-clearance gate: an explicit override, used as a fallback because the network has no circuit that encodes rim clearance.** It fires only when all three conditions hold:
   - the grip site is 1.2-3.5 cm above its handle centre;
   - it is within 13 cm of the pot centre (8.4 cm wall + 4 cm finger half-opening + margin), tested with 4 planes;
   - the pot rests on the table (pot centre below 0.91 m).

   When it fires it subtracts 4 from the shoulder (j2) and 0.5 from the elbow (j4) pre-activations. It is built from 13 layer-0 units and 2 layer-1 units. These were chosen as the units whose replacement by their mean changes the actions least, and their old contributions were folded into the biases.

   Strength 4 is the smallest value that turns 100% of the recorded target stall commands upward. The built gate matches the ideal rule with correlation 0.98/0.996.

**Alternatives compared** (surrogate, target / training, P(no rim wedge on either arm)):

| Variant | Target | Training |
|---|---|---|
| Original | 0.612 | 0.743 |
| E1 only | 0.618 | 0.784 |
| Gate only | 0.683 | 0.828 |
| E1 + gate, strength 3 | 0.73 | 0.84 |
| **Submitted (E1 + gate, strength 4, pot-resting condition)** | **0.791** | **0.844** |

Rejected:
- scaling the shoulder (j2) output row, which made the hold sag 1.3-4.5 cm;
- exaggerating the gripper-to-handle offset, which gave no gain;
- coupling the joint drives to grip state, which deadlocked;
- a robot1 hold-pose joint shift, which overshot during the approach;
- a gate on distance to the handle, which reached the grasp zone less often;
- gate variants with a "gripper open" condition, which did 0.04 worse.

Across the gate parameters tested (radius 12.5-13.5 cm, band edges ±0.5 cm), the target result stays at 0.70-0.80.

**EXPECTED**
- **Stalls.** At recorded target stall states, the submitted network turns the downward push into lift (robot0 -22 → +7 mm, robot1 -12 → +21 mm) while keeping about 24-28 mm of lateral command.
- **Holds and safety.** The gate is off in all target grasped and lifted states. In the simple hold model, holds rise about 0.6-1.8 cm.
- **Coverage.** The gate acts on 59%/67% of the observed stalls. Several recorded failures (seeds 1, 3 and 10) remain unaddressed: the gripper there is far sideways, below the band, or at a radius that overlaps real side-bar grasps.
- **Estimate.** Target success should rise from about 27% to roughly 40-55%. Confidence is low to moderate because contact after unloading could not be modelled. Training success should stay about the same or improve slightly.

**CODE**
- E1 joint shift and weight fold: runs 80 and earlier.
- Unit means: run 94. Gate builder: run 98. Unit ranking: run 102. Normalisation vector restored: run 103.
- Submitted edit WG5: built in run 114, saved in run 115, checked in run 116.