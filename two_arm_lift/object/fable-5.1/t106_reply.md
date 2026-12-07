HYPOTHESIS: The target pot body is ~1.2x larger (handles 2.8 cm higher, 1.4 cm further out); the policy's feed-forward descent brings the fingertips onto the top of the handle loop earlier (while the down command is still strong) and further inboard than in training, where the hand wedges instead of sliding onto the bar as it does in training.

The two finger joints are only loosely coupled in the data (corr −0.49; one finger can be pushed while the other stays open), so reading the mean opening is the right, robust choice: with it the gate is unchanged at all 21 stall onsets (0.49–1.0), the t=0 states are cleanly excluded (unit = −1 in all 20 episodes), training gate activity is identical (1743/928 steps), and the float now stays available in the long stalls where only one finger was pushed in (arm0 target on-steps 2522 → 3207). Since the Q units feed only the gates, the gate-off behaviour is identical to candidate 3 (hold-phase mean |da| 0.033, bias ≤ 0.03). I save this as the final candidate (best_4) and update the notebook with the findings of runs 81–105.

```python
for n in NAMES: save_edit(n, W4[n])
if os.path.exists('/work/best_4'): shutil.rmtree('/work/best_4')
shutil.copytree('/work/edited', '/work/best_4')
print('saved == W4:', all(np.array_equal(load(n), W4[n]) for n in NAMES))
notes_add = """
## Runs 81-105 (continuation)
- Sign check: rel_in_handle_frame 'up' = eef-handle (opposite of obs15/18); handle frame axis0 = inward (handle->pot centre), so positive 'out' in notes = inboard.
- KEY: the stall contact (hand stationary ~2cm above handle, fingers open 35-41mm, pads on top of loop members, 1-9cm inboard) ALSO occurs in training (41 arm-eps):
  there it lasts 1-10 steps, then the hand itself moves 2-5cm toward the bar and 1.5-3cm down to grasp (pot moves <1cm). Target failures: hand does not move at all for 60+ steps;
  target successes recover like training after 5-24 steps. Quasi-static force (pinv(J^T)*kp*dq): tan/normal ~0.75 in both envs; target failures press harder (8.2N vs 4.8N normal)
  because contact happens earlier in the descent profile. Exact wedging mechanism not resolvable from data; float removes the normal force either way.
- Grasps in training land on any loop member (bar 55%, corner, side post 24%); wrist yawed ~45deg to handle; so sliding onto any member suffices.
- Flaw in cand2: gate ON at t=0 in 5/20 target arms (home pose 3.1-6.5cm above higher handle, arm still) -> flips policy's j1=+1 to -1 for 1-3 steps. Never in train (5.7-10cm).
- Long static stalls: policy gripper output drifts, fingers half-close (qpos 0.015-0.029 after ~80 static steps); seed 9 arm0 closes fully at t=321.
## Candidate 3/4 'float + gripper-open' -- CURRENT BEST (/work/best_4, saved run 105)
cand2 + units Q0=177 (arm0, cols 65/66), Q1=101 (arm1, cols 115/116): +1 when mean finger opening (q_f1-q_f2)/2 > 0.025 (Kq=1000, 2mm width). Gates read 6 units, b1=-5G.
Params exactly as cand2: K=400 band(-0.038,-0.010), Kv=200 vthr=0.012 (0.6mm/step), Kp=300 lift 0.92, G=4, d0=(j1 -4.5, j5 +1.2), d1=(j1 -2.5, j5 +0.8).
Checks: all 21 target stall onsets covered (gate 0.49-1.0, same as cand2); t=0 bursts gone (Q=-1 at t=0 all eps); early t<10 on-steps = genuine onsets only.
Train: grasped/hold on-frac 0.0000/0.0008; pre-grasp on-frac in grasping arms 6.1%/7.2% (median 8 steps, at natural contact pause); hold mean|da| 0.033 bias<=0.03; approach mean|da| 0.041.
best_3 = same with single-finger Q (col 65/115) -- superseded.
"""
with open('/work/notes.md','a') as f: f.write(notes_add)
print(open('/work/notes.md').read()[-1500:])
```