HYPOTHESIS: The target gripper is weak (its fingers stall under contact load and cannot hold against the handle), so finger 0 gets stuck on the handle face while the policy, which reads gripper opening mostly from finger 1, keeps pushing (eps 5, 14), and in the hold finger 1 "closes on nothing", which the policy answers with a weak pull (ep 1).

FINAL ANSWER

**DIAGNOSIS**

The target environment differs from training only in the gripper, which is weak under load. Arm tracking, door dynamics and handle dynamics are the same, and free finger motion has the same speed. This causes two failure types.

- **Entry jam (eps 5, 14).** The policy sweeps in sideways and opens the fingers as it arrives. When finger 0's tip lands on the handle's front face, the training finger slides across it, but the target finger sticks by friction under the arm's forward push. The policy gates its advance about 85% on finger 1, which opens freely, so it reads "gripper open" and keeps pushing. In ep14 the blocked push also presses the handle down, and the gripper ends up beside a turned handle.
- **Weak hold (ep 1).** The gripper cannot squeeze the handle. The handle pushes finger 0 to its 0.040 limit and finger 1 closes on nothing. The policy reads this as a closed, empty gripper and commands less pull, so the door sags below 0.3 rad.

**EVIDENCE**

- **Outcome.** The target succeeds in 17/20 episodes (failures 1, 5, 14) against 18/20 in training on the same initial states.
- **Lag.** Finger 0 lags finger 1 by more than 3.5 mm in 52% of target entry states against 2.9% in training. Healthy training entries have a 99% lag quantile of 2.97 mm.
- **Friction.** In ep5 the finger position follows the sideways handle offset (correlation 0.986), and the tip stays at one spot on the handle (9.4 mm, spread 0.34 mm). Stalled fingers free themselves at the handle's far edge, about 22 mm.
- **Policy response in jams.** In the 347 stalled, non-pinned lag states of the target data the original advances (median -0.91 on the depth axis) and dithers the gripper command around zero.
- **Hold.** Target hold has finger 0 at 0.040, finger 1 at -0.0004 and the handle 23.7 mm off-centre. Training hold has 0.0245, -0.0069 and 7.4 mm.
- **Pull command.** Commanded door opening in ep1 is 67 mrad/step, the lowest of all target episodes. Episodes resting below the limit command 74-90, those at the limit 89-146, and the training hold averages 115.5.
- **Door unchanged.** Realised over commanded opening is 0.0370 in training and 0.0365 in the target. Opening from 0.05 to 0.30 rad takes 40 against 44 steps, and the handle turns in the same time.

**FIX**

The submitted edit, called Q3 in my notes, changes all six tensors and has two parts.

1. **Finger re-read (preferred kind: what the policy reads from its inputs).** In every layer-0 unit, 29% of the finger-1 weight is moved to the mirrored finger-0 input (W0 columns 60 and 61, plus b0). The change is exact for symmetric fingers. The share 0.29 is the value at which the target hold configuration reads the same as the training hold.
2. **Gated depth relief (fallback kind: a gated additive output correction).**
   - Three layer-0 units become detectors: lag (finger 0 more than 3.5 mm behind finger 1, gated off as the handle turns or the door opens), pinned (finger 0 held fully closed), and finger moving (finger-0 speed above 0.03 m/s).
   - One layer-1 unit is a relay that is on only for "lagging, not pinned, not moving".
   - When on, it adds a depth-only retreat along a data-fitted joint direction and a firm open-gripper command. The retreat is strong enough to flip the policy's forward push into a near-maximum retreat.
   - In pinned states the pinned detector injects the network's own original-minus-reread hidden shift (cosine 0.986), so baseline behaviour is kept there.
   - The four replaced units were the least important of their layers, and their mean contributions are folded into the biases.

I used the fallback kind for part 2 because the network's own "gripper closed" reaction couples the retreat with sideways and along-handle motion. Extrapolating it carried currently successful episodes into a zone where an open gripper is blocked short of the handle.

Alternatives compared:

| Alternative | Result |
|---|---|
| Earlier gripper opening (output-weight change) | Leaves the stuck push and the hold pull unchanged |
| Re-read only | Fixes the pull, but the stuck push stays forward |
| Injecting the network's own closed-gripper response (2.5 cm and 4 cm versions) | Rejected for the coupled motion described above |
| Relief without the finger-moving veto (Q) | Would retreat for 10 steps at the release in ep9, which opens the door only at step 497 of 500 |
| Relief also in pinned states (Q4) | Rejected: training eps 9 and 56 show that early release from the low pinned geometry ends blocked short |

**EXPECTED**

I could not run the edited policy, so everything below is predicted from forward passes on recorded states.

- **Jams.** At the jam onsets the command flips from push to retreat: ep14 at step 52 (-1.32 to +1.60) and ep5 at step 45 (-1.35 to +1.80). All 347 stalled-lag states get a retreat with the gripper commanded open.
- **Hold.** ep1's commanded opening rises from 67 to 108, and every target episode is at or above 100, inside the training range.
- **Normal operation.** With all gates off the edit deviates from the re-read network by about 0.01 per joint. The relay never fires in the pull or hold phases.
- **Gate margins.** Moving the speed veto between 0.02 and 0.04 m/s, or the lag threshold between 2.5 and 4.5 mm, barely changes which states get relief (507 jam states at every veto setting; 490-516 across lag thresholds).
- **Cost.** Commanded handle turning is about 6% lower (median ratio 0.94), which is a few steps of delay.

My estimate for the target is roughly 90%, against a baseline of 85% measured on only 20 episodes; the uncertainty is large. Training success should stay near 94%.

Not addressed:
- **Pinned starts.** About 10% of target episodes start with finger 0 pinned and are left to baseline behaviour. ep9 of this kind succeeded with only 3 steps to spare, so some of these will fail.
- **Blocked short.** The dead end with open fingers blocked short of the handle is a flaw of the base policy seen in training episodes 34, 49 and 78.

The remaining risk in the jam relief is that the relay chatters between relief and push while the finger walks across the handle face. I expect this to converge in a few cycles but could not test it.

**CODE**

- Run 75 built the re-read, the lag and pinned detectors and the relay (edit Q).
- Run 80 added the finger-moving veto and produced the Q3 weights.
- Run 86 saved all six Q3 tensors to `/work/edited`, with a copy in `/work/best_4`.
- Runs 85, 86, 95 and 97 verified the saved files.

The run numbers 75 and 80 come from my notes and the last output before the restart, since I could not see those blocks in this session.