HYPOTHESIS: The target gripper's command ramp is ~3.05x slower. The policy holds at its learned grasp height only while it senses training-speed finger closing, so in the target it lifts before contact. Fix A recalibrates the finger-velocity reading and flips the decisive step from "lift" back to "hold/descend".

The decisive-step test supports fix A. In seed 9 at step 69, the first step at grasp height and the point where training and target diverge, the intent changes from dz +8.4 (lift) to -40 (hold/descend). Across target episodes, at the step where the hand first stops descending with the fingers still open, fix A makes dz more negative in 15 of 18 cases (e.g. seed 0: -11 → -42, seed 18: -18 → -43, seed 17: -22 → -41). It has no effect where the fingers had already stalled (seeds 3, 14, 15, v ≈ 0), which is the separate stall-and-dither mode (mainly seed 3). Later steps on recorded trajectories still carry, but those states already contain the original policy's lift momentum. I'll save fix A as the current candidate, keep a copy, and update the notes. Then I'll check whether the training-recorded release decisions for seeds 4/17 were also late, to decide whether a release-side component is needed.

```python
save_edit('W0', W0A.astype(load_original('W0').dtype)); save_edit('b0', b0A.astype(load_original('b0').dtype))
import shutil
if os.path.exists('/work/best_1'): shutil.rmtree('/work/best_1')
shutil.copytree('/work/edited','/work/best_1')
print(edited())
with open('/work/notes.md','a') as f:
    f.write("""
## Fix A saved (run 38/39): W0[:,62:64]*=3.05, b0 += W0col*mean*(k-1)/sd  (copy in /work/best_1)
- k=3.05 from free finger speed plateau (train 0.0634 / target 0.0208 m/s).
- Decisive step test: at the step where hand first stops at grasp height with fingers open, A turns dz more negative in 15/18 eps
  (seed 9 t=69: lift +8.4 -> -40 hold). No effect when fingers already stalled (v~0; seeds 3,14,15).
- Onset metric (recorded states at original carry onset): carry frac 0.75 -> 0.60; mean dy 27 -> 19 mm/step.
- Train env: mean |da_arm| change 0.12 (largest when fingers move).
- Remaining issues: stall+a7 dithering (seed 3); release dead time 20 vs 7 steps (seeds 4,17 dropped outside).
""")
# training release info for seeds 4 and 17
for s in [4,17,0,9]:
    r=rtr[rtr.seed==s]
    print('train seed',s, r[['rel_cmd','open_step','delay','milk_at_cmd','milk_at_open']].to_string(index=False, header=False))
print(rtg[rtg.seed.isin([4,17])][['seed','rel_cmd','open_step','milk_at_cmd','milk_at_open']].to_string(index=False))
```