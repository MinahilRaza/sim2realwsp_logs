HYPOTHESIS: The target environment delays every action by 2 control steps and uses a weaker joint tracking gain (kp about 30 instead of 50); the force-limited handle turn then lags the arm's posture, and the policy, which leans joint 1 toward a posture-dependent target angle, stops pushing at q1 of 0.85-0.9, before the handle reaches the 1.2 rad that releases the latch.

The new edit is saved and copied to `/work/best_3`: row 1 of `W2` and `b2` times 3, the `W0` column of joint 1's acceleration times 1/3, the `W0` columns of the velocities of joints 4 and 6 times 0.65, and the matching `b0` corrections. The implementation is exact (the edited network equals the original on rescaled inputs with row 1 scaled, to 5e-8), and `W1` and `b1` are untouched.

One check did not come out as I predicted, and I want to be straight about it. On recorded states the fast step-to-step content of joint 1's command is about three times the original (0.50 against 0.17 in the approach) and the acceleration-reading change barely lowers it (0.52 to 0.50). So that fast content is fed in from other inputs and not from joint 1's own acceleration reading. What the acceleration change does, according to the loop model, is break the self-sustaining loop from joint 1's command through its own acceleration back to the command; it does not filter jitter arriving from elsewhere. The joint barely moves in response to command jitter at that time scale, so I expect this to be harmless, but it is a residual risk in the unsaturated phases.

I will now write the notes, then assemble the final comparison for the saved edit against the original and the old edit on the training rollouts as well: action changes by phase, gripper sign flips, and the near-approach and hold behaviour.

```python
notes2 = r"""

## FINAL REVISION (runs 70-76): saved edit is now /work/best_3
- Approach failures (5-6% in both envs: train eps 9,34,49,56,78; target ep 9): hand reaches the handle before it is clear of it and gets stuck beside the lever
  (grip site 3-4 cm off, fingers fully open afterwards). Associated with joint 1 not retracted enough (min q1 in approach: target failure +0.029 vs engaged <= +0.005;
  train failures median +0.013 vs engaged -0.013) and early arrival. Not addressed by the edit; edit retracts joint 1 slightly faster (helpful direction) and
  descends ~15% faster in near approach (a1 0.72 -> 0.83); net effect on hand height estimated a few mm either way.
- Measured quantities for the row-1 factor (run 69): handle deficit at q1=0.7 for the failing placements 0.167 rad (0.10-0.25); 0.96 rad handle per rad q1 at full push;
  ramp slope -3.85 per rad -> push must stay saturated ~0.174 rad longer: factor 2.5 gives 0.156, factor 3 gives 0.173.
- Population estimate over the 100 placements (run 73; handle@q1=0.7 = 2.541 - 22.6*proxy, sd 0.057; total sd 0.074; 5% approach failures):
  original 0.56 (model expects 9.7 of 20, observed 11) | row1 x5/3 0.77 | row1 x2.5 0.84 | row1 x3 0.86 (0.77-0.91 for release angle 1.25-1.15).
- Joint-1 acceleration reading scaled by 1/factor (runs 74-75): removes the stability cost of the stronger row on both plants.
  target plant fast/slow unstable fractions: approach .03/.00, near .00/.02, turn .03/.08, late 0, hold 0.89 (original .12/.00, .18/.00, .28/.07).
  kp 35: .13/.02, .10/.07 (original .25/.02, .37/.02). training plant: approach 0 fast, chatter .07 (original .23), hold 0.91; without it hold chatter 42-73%.
  factor 3.5: near .08 (kp35 .20), hold 0.92-0.96; factor 4: hold marginal (kp 35: 15% unstable). Two-state finals: 2.5 -> 1.206, 3 -> 1.219, 3.5 -> 1.228, 4 -> 1.234 (mean of 7).
  Velocity reading of joint 1 also scaled: turn slightly worse -> not used.
- Caveat (run 76): on recorded states the 2-step content of pre-clip a1 is ~3x original (approach 0.50 vs 0.17) and the acc-reading change barely lowers it;
  the acc change breaks joint 1's own acceleration loop (loop model), it does not filter jitter from other inputs.

## CURRENT BEST (saved run 76, /work/best_3):
   W2,b2 row 1 x 3.0 ; W0 column joint_acc[1] (obs 43) x 1/3 ; W0 columns joint_vel[4], joint_vel[6] (obs 39, 41) x 0.65 ; b0 corrections. W1,b1 untouched.
   Superseded: /work/best_2 (row1 x2.5 + wrist), /work/best_1 (rows 0-3 x1.539 + wrist).
"""
with open('/work/notes.md', 'a') as f: f.write(notes2)

W_final = current_weights()
def action_changes2(D, eps, name, Wd):
    O_ = D['obs'][eps]; flat = O_.reshape(-1, 64)
    p0 = preclip(W_orig, flat).reshape(O_.shape[0], O_.shape[1], 8); p1 = preclip(Wd, flat).reshape(O_.shape[0], O_.shape[1], 8)
    c0, c1 = np.clip(p0, -1, 1), np.clip(p1, -1, 1)
    print(f"\n{name}")
    for k_, m_ in phase_masks(O_).items():
        if m_.sum() < 20: continue
        d_ = (c1 - c0)[m_]
        print(f"  {k_:26s} mean change a0..a7 {np.round(d_.mean(0), 3)} | a1 {c0[..., 1][m_].mean():+.2f} -> {c1[..., 1][m_].mean():+.2f} (|a1|=1: {np.mean(np.abs(c0[..., 1][m_]) >= 1):.2f} -> {np.mean(np.abs(c1[..., 1][m_]) >= 1):.2f}) | gripper sign flips {np.mean(np.sign(p1[..., 7][m_]) != np.sign(p0[..., 7][m_])):.3f} | max other-joint mean |change| {np.abs(d_[:, [0, 2, 3, 4, 5, 6]]).mean(0).max():.3f}")

action_changes2(tr, list(range(100)), "TRAINING rollouts, saved edit vs original", W_final)
action_changes2(tg, list(range(20)), "TARGET rollouts, saved edit vs original", W_final)
action_changes2(tg, list(range(20)), "TARGET rollouts, OLD edit (best_1) vs original", W_edit)
```