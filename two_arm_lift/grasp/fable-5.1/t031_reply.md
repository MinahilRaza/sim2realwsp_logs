HYPOTHESIS: The network's lift trigger is mainly a "robot0 fingers have stopped" detector on the finger-velocity input plus arm/time cues; the half-speed target gripper makes slowly closing fingers read as stopped, so robot0 lifts before the fingers close on the handle; recalibrating the finger-velocity reading (×3 on the 30 pure detector units, ×2 on the 14 dual-function units) fixes the lift timing with small side effects.

The state-independent trigger curves confirm the recalibration: at the target's closing speed (−0.03 m/s) the original policy still lifts (lift output 1.95, joint-1 −0.32), whereas the two-tier A3/B2 edit gives 0.48 / +0.46 — below the original's response at the training closing speed (−0.06: 1.37 / +0.09) — while leaving v = 0 unchanged (2.23). No hard gripper-command reversals appear at slip events (0%, correlation 0.976). I therefore replace the saved uniform edit by the two-tier edit (keeping the uniform one in /work/best_1 and the new one in /work/best_2), verify that only the robot0 finger-velocity columns of W0 (44 rows) and the corresponding b0 entries changed, and record everything in the notes.

```python
kA, kB = 3.0, 2.0
Wfinal = edit_two_tier(kA, kB)
save_edit('W0', Wfinal['W0']); save_edit('b0', Wfinal['b0'])
Wchk={n: load(n) for n in NAMES}
print('edited:', edited(), '| saved==computed:', all(np.allclose(Wchk[n],Wfinal[n]) for n in NAMES))
dW=np.abs(Wchk['W0']-W['W0']); print('changed cols', np.where(dW.max(0)>0)[0], 'changed rows', (dW.max(1)>0).sum(), 'b0 changed rows', (np.abs(Wchk['b0']-W['b0'])>0).sum(), 'max b0 change', np.abs(Wchk['b0']-W['b0']).max().round(4))
print('W1,b1,W2,b2 unchanged:', all(np.array_equal(Wchk[n],load_original(n)) for n in ['W1','b1','W2','b2']))
os.makedirs('/work/best_2',exist_ok=True)
for f_ in os.listdir('/work/edited'): shutil.copy(os.path.join('/work/edited',f_), '/work/best_2/')
np.save('/work/tierA_units.npy', np.array(sel_units)); np.save('/work/tierB_units.npy', np.array(tierB))
open('/work/notes.md','a').write(f"""
## Runs 25-30: unit-selective recalibration (CURRENT BEST, saved run 30, copy /work/best_2)
- Uniform k=2.5 side effect: during fast finger opening (steps 3-10) robot0 joint2 action reversed (integrated -0.41 rad vs natural std 0.19) -> network uses opening-velocity transient as early clock.
- Per-unit counterfactuals (k=3 on one unit's qvel weights): L_i = increase of target pre-contact j1 sum; A_i = early-approach joint deviation.
  Tier A (30 units, L>0.08 & A_abs<0.004): {list(map(int,sel_units))}
  Tier B (14 dual-function units, L>0.15 & A_abs>=0.004): {list(map(int,tierB))}
- EDIT: W0[i,67:69] *= 3 for tier A, *= 2 for tier B (+ exact b0 correction for normalisation mean). 
  Metrics: target pre-contact j1 sums min +2.1 mean +7.6 (orig min -5.1, 7 of 15 negative); early dev j2 -0.115 rad; train mean|da| appr/clos/hold 0.032/0.016/0.006; post-contact lift -3.74 (orig -4.08).
  Trigger curve at train lift-onset obs: v=-0.03 -> lift 0.48 (orig 1.95; orig at v=-0.06: 1.37); v=0 unchanged 2.23.
- Alternatives compared: uniform k=2.5 (/work/best_1): same lift fix, larger approach side effect; b2[7] bias shift (close earlier): rejected (premature closing 45-83%).
""")
print(open('/work/notes.md').read()[-1500:])
```