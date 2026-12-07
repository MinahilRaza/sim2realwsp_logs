HYPOTHESIS: Edit 1 (the gz < -3 cm gate on the gripper command) is complete as saved, and a final check of tensor shapes, dtypes, NaNs and the edited policy's behaviour on the recorded failure trajectories will confirm it is ready to submit.

Run 108 gave the retry evidence. In all 9 recorded episodes that passed through the gate state and recovered on their own, the sequence was the same: fingers fully open (fs > 70 mm), then a re-approach, then a final lift. That took a median of 115 steps (range 33-258), so a retry needs room, and the gate leaves at least 180 steps in 7 of the 9 training failures and 384 in target ep 15. The last checks use the saved weights. I'll check names, shapes, dtypes and finite values against the originals. I'll also look at the edited policy's gripper command along the recorded target ep 15 and train ep 57 and 65 trajectories (it should be -1 whenever the cube is more than about 3 cm below the eef), count the steps where the edit changes a7 by more than 0.5, and confirm that these are only gate steps. Then I'll update the notes file with the final summary.

```python
import numpy as np
Wf = {n: load(n) for n in NAMES}
ok_shapes = all(Wf[n].shape == SHAPES[n] for n in NAMES)
print("shapes ok:", ok_shapes, " dtypes:", {n: str(Wf[n].dtype) for n in NAMES}, " finite:", all(np.isfinite(Wf[n]).all() for n in NAMES))
print("changed tensors vs original:", {n: bool(np.any(Wf[n] != load_original(n))) for n in NAMES})
changed_rows_W0 = np.where(np.any(Wf['W0'] != load_original('W0'), axis=1))[0]
changed_rows_W1 = np.where(np.any(Wf['W1'] != load_original('W1'), axis=1))[0]
changed_cols_W1 = np.where(np.any(Wf['W1'] != load_original('W1'), axis=0))[0]
changed_cols_W2 = np.where(np.any(Wf['W2'] != load_original('W2'), axis=0))[0]
print("W0 rows changed:", changed_rows_W0, " W1 rows changed:", changed_rows_W1, " W1 cols changed:", changed_cols_W1, " W2 cols changed:", changed_cols_W2)
ao = policy_act({n: load_original(n) for n in NAMES}, ALL_O); ae = policy_act(Wf, ALL_O)
gz_all = ALL_O[:, 9] * 100
big = np.abs(ae[:, 7] - ao[:, 7]) > 0.5
print("steps with |d a7|>0.5:", big.sum(), " of which gz<-2.9:", (big & (gz_all < -2.9)).sum(), " max gz among them:", gz_all[big].max())
print("steps with |d arm|>0.1:", (np.abs(ae[:, :7] - ao[:, :7]).max(1) > 0.1).sum(), " max |d arm|:", np.abs(ae[:, :7] - ao[:, :7]).max())
for nm, O, e, ts in (("TG ep15", TG_O, 15, (100, 116, 130, 200, 300, 450)), ("TR ep57", TR_O, 57, (60, 74, 100, 200, 300)), ("TR ep65", TR_O, 65, (60, 74, 100, 200, 300))):
    a_o = policy_act({n: load_original(n) for n in NAMES}, O[e]); a_e = policy_act(Wf, O[e])
    print(nm, "t, gz(cm), a7 orig -> a7 edit:", [(t, round(float(O[e, t, 9]*100), 1), round(float(a_o[t, 7]), 2), round(float(a_e[t, 7]), 2)) for t in ts])
# per-phase change on clean target lifts: mean |d arm| and |d a7| from 20 steps before to 100 steps after lift
d_arm, d_a7 = [], []
for e in [1, 2, 3, 4, 5, 7, 9, 10, 11, 12, 13, 14, 17, 19]:
    t = np.where(TG_O[e, :, 2] > 0.84)[0][0]
    sl = slice(t - 20, t + 100)
    a1 = policy_act({n: load_original(n) for n in NAMES}, TG_O[e, sl]); a2 = policy_act(Wf, TG_O[e, sl])
    d_arm.append(np.abs(a2[:, :7] - a1[:, :7]).mean()); d_a7.append(np.abs(a2[:, 7] - a1[:, 7]).mean())
print("clean target episodes (lift-20..lift+100): mean |d arm| %.4f  mean |d a7| %.4f" % (np.mean(d_arm), np.mean(d_a7)))
with open('/work/notes.md', 'a') as f:
    f.write("""
## FINAL (after run 109): submitted = EDIT 1 (/work/best_1 == /work/edited)
- Gate on gripper_to_cube z (obs 9): a7 forced to -1 when cube more than ~3 cm below eef (gz<-3cm). Units: L0 44, L1 70, W2[7,70], b1/b2 compensation.
- Coverage (recorded): train 9/9 failures, 18/100 eps touched (9 successes: brief or self-recovered); target ep15 (384 steps, permanent failure) and ep16 premature close (4 steps).
- Rejected: input shrink joint_vel/acc (run 91), delay-close gate on onset gz (run 92), yaw alignment (run 93), finger-opening offset (run 103), frozen-tilt release gate (run 105-106; target-only, speculative, ~5 extra units).
- Not covered: target ep 6 (early high close after pre-grasp contact kick, hold chatter, no lift), tilted frozen holds (ep 16, 18).
- Expected: train 91 -> ~94-96, target 17/20 -> ~18/20 (SE ~7 pts; low-moderate confidence).
""")
print("notes updated")
```