HYPOTHESIS: The target delays every action by 2 control steps and has a softer arm (kp ≈ 37.5 instead of 50). This destabilises the feedback loop, mostly through joints 0, 2, 4 and 6. The resulting 7-14-step limit cycle makes the policy grasp too high, miss, or open the gripper for several steps at a time.

FINAL ANSWER

**DIAGNOSIS**

1. There are two differences in the target:
   - A pure 2-step (100 ms) delay on all actions, arm and gripper.
   - A softer arm controller, kp ≈ 37.5 with critical damping.
2. I found no evidence of a sensor offset, added payload or extra grip slip.
3. The policy's feedback is too strong for the added lag. Its fast but harmless 2-step chatter in training becomes a slow, large oscillation in the target.
4. The oscillation wobbles the approach and closes the gripper too early and too high. While holding, it commands "open" for several consecutive steps.
5. The late failures have more than one mechanism. Seeds 23 and 44 still hold the cube until the end, but it hangs at about 37-42 mm, around the 40 mm limit. Seeds 34, 37 and eventually 47 lose it.

**EVIDENCE**

- **Delay:** the first action gives exactly zero arm and gripper motion for two steps. One-step velocity models peak at delay 0 in training (R² 0.9975) and at delay 2 in the target (R² 0.9979).
- **Softness:** the acceleration fit gives kp ≈ 51 in training and 38 in the target. Gain and decay per step match a critically damped model with kp 50 and 37.5. That formula is a remembered one, checked against the data.
- **Grip:** slip while holding is not larger overall in the target (rms per step x 0.03, y 0.10, z 0.14 mm, against 0.19, 0.05, 0.25 in training; y is larger).
- **Oscillation:** recorded joint-velocity spectra peak at about 2 steps in training and 7.4-14 steps in the target. I did not use these spectra to build the loop model. The approach window is only 50 steps, so its periods are coarse.
- **Open commands while held:** runs average 1.00 steps (max 2) in training and 3.09 steps (67% of runs ≥ 3) in the target.
- **Localisation:** joints 0, 2, 4 and 6 carry 82/85/81% of the unstable modes in approach/grasp/hold, and joints 1+3 carry 8-9%.
- **Grasp height:** the gripper site rests at ~63 mm in both environments. The cube centre sits on average 0.4 mm below it in training and 9.8 mm below it in the target. A high grasp therefore leaves little height margin.

**FIX**

- **Edit:** W2 and b2 rows 0, 2, 4, 6 are multiplied by 0.4 and row 5 by 0.5. Rows 1, 3 and the gripper row are unchanged. It is a rescaling of selected output rows ("how strongly it acts"), with no gating, no new controller and no fitted weights.
- **Why these rows:** they carry the unstable modes. Rows 1 and 3 keep the trained descent and lift, which use momentum. The zero-action set is unchanged, so rest poses should be preserved.
- **How it was chosen:** by hand, after comparing 48 distinct weight edits (about, counted from the printed lists) plus the original. The scores were stability on the identified linear model, motion direction and recorded-state tables. Most scores used the same recorded states that guided the choice; the target-recorded states in run 18 were only used afterwards.
- **Alternatives that failed offline:**
  - Adding lead to the velocity inputs made the target loop worse (approach radius 1.11 to 1.26).
  - Removing the acceleration and/or velocity inputs left the target unstable.
  - Uniform arm scaling was stable but hovered at z ≈ -15 mm with the gripper still open.
  - Smaller gains on rows 1 and 3 made the arm turn up before closing.
  - Rescaling velocity columns by 1/s was marginally unstable.
- **Reversed decision:** I saved a version with a +0.065 gripper bias in run 21. I withdrew it because it closes about 3.4 mm higher and target grasps are already too high. I also corrected two statements of mine: the joint shares (first stated as 86-90%), and an initial near-zero share for joints 1 and 3, which came from zeroing saturated rows.

**EXPECTED**

- On the identified target loop, the spectral radius (median/90th percentile) changes as follows:

| Phase | Original | Edited |
|---|---|---|
| Approach | 1.107 / 1.139 | 0.995 / 1.003 |
| Grasp | 1.164 / 1.265 | 0.964 / 0.992 |
| Hold | 1.130 / 1.197 | 0.972 / 0.990 |

- For delay 1-3 and kp 30-50, the 90th percentile stays ≤ 1.02 (hold, kp 50, is the worst case). In the original it reached 1.27.
- These are linear, local results on my fitted model, with no rollouts. Saturated actions, contact and the cube are not in it.
- The training-loop figures printed in run 24 under "mask removed" were in fact computed with the masked version. In run 17 the edited training loop was stable (90th percentile ≤ 1.00 in all phases).
- I expect the first grasp to be deeper and steadier and the hold to be smooth, so target success should rise clearly from the original. I cannot give a measured number, and the true original target rate is unknown because the 20 episodes were selected. My rough guess is 70-90%, with low confidence. I expect the training result to stay near its 91%, also unmeasured.
- The main risk is a wrong model of contact. Another is the approach: lateral corrections are now about 2.4 times slower than in training, at a restoring rate of 0.32/step against 0.78. That rate was measured with velocity inputs held fixed.

**CODE**

- Run 24 computed and saved the submitted edit (W2, b2).
- Run 21 saved an earlier version with the gripper bias, now superseded.
- The analyses behind it are runs 1-10, 12-14 and 16-23. Runs 11 and 15 crashed on my own bugs, and no conclusions were drawn from them.