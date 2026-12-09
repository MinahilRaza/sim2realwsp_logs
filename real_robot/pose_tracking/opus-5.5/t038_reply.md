HYPOTHESIS: The near-goal 4–5 Hz oscillation on the robot is driven by the policy's velocity read-outs (joint velocities and fingertip velocity, plus the rattling gripper velocity f1x qd). Their high-frequency loop gain is too large for the robot's command path (`predict(0.2)` passing ~80% of the filtered target directly, sampled at ~9.2 Hz near the policy's natural 5 Hz dither).

Both side checks came out negative, which simplifies the edit. Removing the saturated body commands from the action history moves goal 0's commanded fingertip 1 cm further away, so the policy is not hindered by anticipating body motion. Goal 0 stays a geometric/strategy limit shared with training, and I will leave it. The robot's gripper-position offset changes arm targets by at most 2.5 mrad, which is negligible. I will now save edit A on W0 only:
- the columns of the six arm joint velocities and of the fingertip velocity, in all six history frames, scaled by κ = 0.5;
- the gripper-velocity (f1x qd) columns set to 0.

The offline checks this edit should pass, which I will run next:
1. At calm states (all velocities ≈ 0) the actions are unchanged.
2. On recorded robot hold-phase inputs the action fluctuation drops by about half.
3. Approach commands shift by under 1 cm on average.
4. Robot loop margin in the high band rises from 0.06 to ≈0.41–0.53 while the low and mid bands are unchanged.

```python
WA = make_edit(0.5, 0.0)
save_edit('W0', WA['W0'].astype(load_original('W0').dtype))
print(edited())
Wcur = current_weights()
print('max |W0 diff| outside velocity cols:', np.abs(np.delete(Wcur['W0']-W_orig['W0'], np.r_[ARMQD6,F1X_QD,TV_COLS], axis=1)).max())
print('col ratio checks:', np.unique(np.round(Wcur['W0'][:,ARMQD6]/np.where(W_orig['W0'][:,ARMQD6]==0,1,W_orig['W0'][:,ARMQD6]),4)), np.abs(Wcur['W0'][:,F1X_QD]).max(), np.unique(np.round(Wcur['W0'][:,TV_COLS]/W_orig['W0'][:,TV_COLS],4)))
import shutil, os
os.makedirs('/work/best_1', exist_ok=True)
for f in glob.glob('/work/edited/*'): shutil.copy(f, '/work/best_1/')
print(os.listdir('/work/best_1'))
with open('/work/notes.md','a') as fh:
    fh.write("""
## Edits
- Goal-0 counterfactual: zeroing body entries of act_hist makes commanded tip worse (0.077->0.086) -> leave goal 0 (geometry/strategy, fails in train too).
- f1x q offset (-0.009) effect <=2.5 mrad -> ignore.
- Return-difference min|1-lam| robot(osc/calm): orig high band 0.06/0.08, low 0.56/0.51, mid 0.77/0.83.
  A kv=0.5: high 0.41/0.53, low 0.53/0.55, mid 0.73/0.85; train high 0.15->0.57. kv=0.4 adds little (low band limits).
  B (output low-pass beta) 0.5: high 0.15/0.41 but mid 0.30/0.54 (worse); 0.7: high .46/.61 mid .38/.59 + ~0.06 s lag. -> A preferred.
- SAVED edit A (run 38): W0 cols hist*_arm_qd (6 arm joints) and hist*_tip_vel x0.5; hist*_arm_qd f1x cols = 0. Copy in /work/best_1.
""")
```