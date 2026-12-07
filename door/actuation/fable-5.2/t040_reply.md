HYPOTHESIS: All 8 action channels are applied 2 steps late and the arm joints track with kp about 30 instead of 50; handle progress is driven by the saturated joint 1 while the unsaturated joints 0, 2 and 3 deliver only 60% of their training force, so in door rotations that need the most joint-1 travel the handle has not reached about 1.03 rad when joint 1 arrives at 0.7 rad, after which the policy's schedule backs off and the handle locks near 1.09 rad; the delay leaves the wrist velocity loops marginal, which limits where gain can be restored.

The edit is saved and verified: W2 rows 0-3 and the matching b2 entries are scaled by 1.539, the joint-4 and joint-6 velocity columns of W0 by 0.6498 with the b0 correction, W1 and b1 are untouched, and the saved policy matches the tested candidate to 2e-15 on recorded states; at the stall states the pre-clip commands are 1.54 times the original on rows 0-3 and unchanged on rows 4-7. A copy is in /work/best_1. The next question is robustness across door placements beyond the 20 target episodes. Failures tracked the door rotation, so I will relate the rotation proxy (handle-door x offset at t=0) to the handle angle reached at joint 1 = 0.7 in the target episodes, then use the 100 training initial states, which sample the placement range more densely, to see how many placements are as extreme as or more extreme than the worst recorded ones, and what success fraction to expect before and after the edit under the full and half of the estimated progress gain. I will also write the notes file.

```python
notes = r"""
# NOTES (door-opening policy repair)

## Diagnosis (runs 1-13, 24, 29-36)
- Target success 11/20 vs train 19/20 on the same initial states. Observations are unchanged (initial obs identical, algebraic relations hold, rewards match obs[t+1]).
- TWO environment changes, both on the action side:
  1. Action delay of 2 control steps on all 8 channels (joints: no motion at t=1,2; gripper: first motion at t=3 instead of t=1).
  2. Joint tracking gain kp ~30 instead of 50 (critically damped): one-step response v[t+1] = A v[t] + B u[t-2] with A=0.549, B=0.056 fitted
     (theory kp=30: 0.552, 0.0570; train fitted 0.451/0.087, theory kp=50: 0.454/0.0878). Stiffness per unit action 1.5 vs 2.5 (accel units).
- Failure mode: 7 of the 9 failures (other 2 fail in train as well) stall with handle ~1.03-1.16 rad, hinge ~0.04-0.06, friction-locked (handle std <0.001 for 200 steps).
  All 7 have door-rotation proxy (handle_x - door_x at t=0) >= 0.068; all successes <= 0.066.
- Mechanism: handle progress is driven by joint 1 (saturated; 0.095 rad/s vs 0.13 in train). Joints 0, 2, 3 are commanded below saturation
  (mean 0.72, 0.68, 0.87) and deliver only 60% force; joint 2 is back-driven (load 1.4-1.9 > delivered 1.0), elbow load reaches capacity 1.5.
  Loaded-speed model v = (B/(1-A)) (u - load) reproduces recorded velocities. Handle angle when joint 1 reaches 0.7 rad: train successes >= 1.03,
  target successes >= 1.03, target failures 0.91-1.00. Policy backs off a1 when q1 > ~0.75-0.8 (posture schedule) -> stall.
- Delay effect: rate-feedback loops oscillate with period ~7-9 steps (vs period-2 chatter in train). Linearised free-arm loop (validated FK,
  rms 0.04 mm): original target vel-type root 0.94/0.96 (approach/turn), unstable in 12%/28% of states; dominated by wrist joints 4 and 6.

## Edits compared (loop model = linearised delayed loop; gain = fixed-load handle-progress gain for the 7 failing episodes)
- plain x5/3 on all 7 arm rows: gain 1.23 but vel-type mode unstable in 82-96% of states -> rejected.
- position look-ahead 0.1 s (W0 velocity columns via kinematic Jacobian): gain 1.03, vel-type mode worse (50-65%) -> rejected.
- rows 0,1,2,3,5 x1.539 + wrist reading x0.65: gain 1.14-1.25; row 5 is counterproductive (joint 5 unloaded, moves against handle tangent).
- CHOSEN (saved, /work/best_1): W2,b2 rows 0-3 x 1.539 (= B_train/B_target); W0 columns of joint_vel 4 and 6 x 0.65 (=1/1.539) with b0 correction.
  gain 1.18-1.28 (all 7 failures predicted >= 1.05 at q1=0.7 vs needed 1.03); loop vel-type unstable 4%/9% (approach/turn), pos-type 5%/17%.
  Training plant: period-2 chatter root p90 1.11-1.15 -> 1.30-1.44 (expect some loss in the training environment).

## Saved in run 39.
"""
with open('/work/notes.md', 'w') as f: f.write(notes)

# door-rotation proxy vs outcome predictor
prox_tg = tg['obs'][:20, 0, 3] - tg['obs'][:20, 0, 0]
h7_tg = np.array([handle_at_q1(tg, e, 0.7) for e in range(20)]); h7_tr = np.array([handle_at_q1(tr, e, 0.7) for e in range(100)])
ok = [e for e in range(20) if e not in (9, 11)]
c = np.polyfit(prox_tg[ok], h7_tg[ok], 1); r = np.corrcoef(prox_tg[ok], h7_tg[ok])[0, 1]
print('target: handle angle at q1=0.7 vs rotation proxy: slope %.1f rad/m, intercept %.3f, corr %.2f' % (c[0], c[1], r))
for e in ok: print(f'  ep {e:2d} proxy {prox_tg[e]:.4f}  handle@q1=0.7 target {h7_tg[e]:.3f}  train {h7_tr[e]:.3f}  {"S" if tg["success"][e] else "F"}')
prox_tr = tr['obs'][:, 0, 3] - tr['obs'][:, 0, 0]
print('\nrotation proxy over 100 training initial states: min %.4f, 10/50/90 pct %s, max %.4f' % (prox_tr.min(), np.percentile(prox_tr, [10, 50, 90]).round(4), prox_tr.max()))
print('fraction of the 100 placements with proxy >= 0.068 (recorded failure range): %.2f ; >= 0.072 (worst recorded): %.2f' % ((prox_tr >= 0.068).mean(), (prox_tr >= 0.072).mean()))
print('training failures: proxies', prox_tr[tr['success'] == 0].round(4))
# also door y / x placement effect: residual of handle@q1 on other placement variables
pred_base = np.polyval(c, prox_tr)
for label, gain in (('no edit', 1.0), ('half of estimated gain (1.115)', 1.115), ('estimated gain (1.23)', 1.23)):
    pred = 0.3 + (pred_base - 0.3) * gain
    print(f'{label:32s}: predicted fraction of 100 placements with handle@q1=0.7 >= 1.03: {(pred >= 1.03).mean():.2f}  (>= 1.00: {(pred >= 1.00).mean():.2f})')
```