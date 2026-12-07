HYPOTHESIS: The target pot body is ~1.2x larger (handles 2.8 cm higher, 1.4 cm further out); the policy's feed-forward descent brings the fingertips onto the top of the handle loop earlier (while the down command is still strong) and further inboard than in training, where the hand wedges instead of sliding onto the bar as it does in training.

The consolidated check confirms the submitted edit (candidate 5): the float never fires while either arm is grasping or the pot is lifted in either environment (0.0000), it is on at all 21 recorded target stall onsets with a net lift and a pull toward the bar (quasi-static force +9.8 N up, −6.9 N toward the bar at the median; the single zero is the half-on first step of seed 19), it no longer fires at t=0, and its footprint outside the gate is a mean action deviation of 0.034 (hold phase bias ≤ 0.03). Compared with the alternatives, candidate 1 (hop along the pinv +z direction) covers only 15/21 onsets and is clipped into a net downward command at the onsets, and candidate 2 (shoulder+wrist float) lifts but drifts inboard with a sometimes-downward force (min −8.7 N) and fires at t=0 in 5/20 target arms. I will record this comparison in the notebook and then give the final answer.

```python
with open('/work/notes.md','a') as f: f.write("""
## FINAL (run 116): submitted = cand5 (/work/edited == /work/best_5)
Comparison on 21 target stall onsets / train data:
 cand1 hop pinv+z: onsets on 15/21; motion when on [in,al,up]=[-22.8,6.6,-16.0] (clipping -> net DOWN); qs force up med -1.9N; train gate-off |da| 0.027; t=0 bursts 1
 cand2 float sh+wrist: 21/21; motion [7.7,0.6,18.5] (inboard drift); qs force up med 4.1N (min -8.7); |da| 0.031; t=0 bursts 5/20 arms
 cand5 float sh+elbow + gripper-open: 21/21; motion [-6.4,10.9,14.1] (toward bar); qs force [-6.9,1.2,9.8]N (up min 0 = half-on step); |da| 0.034; t=0 bursts 0
Gate on-frac while grasped/lifted: 0.0000 in train and target (both arms); pre-grasp on-frac in grasping eps: train 6.1%/7.2%, target 18%/24%.
Runs that build the submitted edit: 95 (build_float2), 105 (build_float3, Q units mean opening), 109 (dvec), 114 (d_new=(j1 -4.5, j3 -1.0); save_edit all 6 tensors).
""")
print(all(np.array_equal(load(n), np.load(f'/work/best_5/{n}.npy')) for n in NAMES), {n: load(n).shape for n in NAMES})
```