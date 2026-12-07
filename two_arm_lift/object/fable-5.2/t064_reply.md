HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m), so its handles and rim sit about 2.8 cm higher and 1.4 cm further out and its body is 2.8 cm wider; the policy's approach is one fixed diagonal motion timed for the training geometry, so it reaches bar-top height while still about 5 cm inside the handle, lands a finger on the rim or bar top and stalls; at steep positive yaw robot1's learned grasp spot beside the pot body is additionally blocked by the wider body; and the absolute hold height leaves a thinner lift margin.

Run 63 explains robot1's steep-yaw bin. In training at yaw above +40 degrees robot1 touches down at about (lateral +53, radial -63) mm from its handle and grasps the side bar close to the pot wall, with its outer finger passing just beside the 70 mm half-width body. In the target the body half-width is 84 mm, so the same spot puts that finger on the rim corner; the predicted touchdown there is (+49, -72) mm with the outer pad about 7 to 12 mm inside the body footprint, regardless of the delay. This is a second, purely horizontal consequence of the larger pot, affecting robot1 in roughly the 16 to 34% of starts with yaw above +20 to +40 degrees. Among the five recorded target episodes in that range, robot1 still grasped eventually in four, so it is a degradation, not a certain failure. Since the current edit (B plus the rebuilt delay at x1.0) is clearly better than anything before, I save it now as the baseline, keep a copy in /work/best_1, verify that the saved tensors reproduce the intended actions, and update the notes. Then I will use remaining runs on the steep-yaw case. The check in this run is that the saved weights reproduce `make_AB(1.0)` exactly and that only W0, b0, W2 rows 1 and 9, and b2 entries 1 and 9 differ from the original.

```python
import shutil
W_final1 = make_AB(1.0)
for k in ('W0', 'b0', 'W2', 'b2'):
    if np.abs(W_final1[k] - W_orig[k]).max() > 0:
        save_edit(k, W_final1[k].astype(W_orig[k].dtype))
print('edited tensors:', edited())
Wc = current_weights()
for k in W_orig:
    dlt = np.asarray(Wc[k], float) - np.asarray(W_orig[k], float)
    rows = np.where(np.abs(dlt.reshape(dlt.shape[0], -1)).max(1) > 0)[0] if dlt.ndim > 1 else np.where(np.abs(dlt) > 0)[0]
    cols = np.where(np.abs(dlt).max(0) > 0)[0] if dlt.ndim > 1 else []
    print(f'  {k}: max |delta| {np.abs(dlt).max():.4f}; changed rows/entries {len(rows)} {rows[:6]}; changed columns {len(cols)} {list(cols[:8])}; max diff to intended {np.abs(np.asarray(Wc[k], float) - W_final1[k]).max():.2e}')
a_saved = policy_act(Wc, obs_tg.reshape(-1, 119)); a_int = policy_act(W_final1, obs_tg.reshape(-1, 119))
print('saved vs intended actions on target data, max abs diff:', np.abs(a_saved - a_int).max())
if os.path.exists('/work/best_1'): shutil.rmtree('/work/best_1')
shutil.copytree('/work/edited', '/work/best_1'); print('copied to /work/best_1:', os.listdir('/work/best_1'))
notes_add = """
## Runs 41-64 (after restart)
- Approach geometry (run 53): train path rel. to own handle is a straight diagonal (radial -70,+81 mm height) -> touchdown (-18,+20) at t=25. Target start (-84,+53): same motion hits
  bar-top height at t=15 while 50 mm inside -> stall (recorded failures sit at (-51,+20)). Delay edit makes gripper rise to ~+79 (= training start height) then follow the diagonal.
- Hover test (run 52): with shoulder forced 0 alignment does NOT converge (clear share 0.2-0.5) -> alignment coupled to shoulder travel; delay must be timed (level 0), not maximal.
- OLD A (d_c2/d_n on original h1) had a BAD interaction with B: phase projection shifted -0.11..-0.19 in target grasp/lift/hold -> +0.4..0.6 push-down bias on r0 shoulder,
  r0 lifting effort halved (run 54/55). DISCARDED.
- NEW A (run 56/58): direction d_B built on h1 of W_B: hi = mean(train early t3-12, target early t3-12), lo = train close t33-41, Gram-Schmidt against
  post/lift/hold time classes (train), grasp/lift/hold phase classes (train+target, under B), and hold-height displacement (+-2.8 cm, train+target). mref_B = close mean.
  gammas = mean of train/target median early shoulder pre-clip under B: r0 3.03, r1 1.97. Projection: early 1.04/0.97, grasp/lift/hold median 0.00 (5-95% +-0.13..0.2), height-flat.
  Predictor (freeze at touchdown, 300 steps), clean r0/r1: TARGET orig 0.24/0.46, B 0.23/0.43, A+B x0.85 0.72/0.75, x1.0 0.84/0.74, x1.15 0.77/0.76 (deadlock <=2%);
  TRAIN orig 0.71/0.89, A+B x1.0 0.75/0.90. Hold effort unchanged vs B (r0 24.3 vs 25.6 mm/step). Footprint in grasped phases: median 0, 5-95% +-0.4 (r0) +-0.27 (r1).
- B verified (run 54): r1 is the height regulator; under B its zero crossing in target is ~2.5 cm higher; grippers stay closed; train unchanged (s ~ -0.06).
- Alignment-specific directions (per robot, from aligned twins): too noisy (hold spread +-0.5), not a stall detector (run 45/51). No clean gate units in h1 (run 57).
- Calibration (run 59): unclean touchdown -> grasp within 100 steps: train 80-89% (r0), target recorded 0-40%.
- r1 weak bin (run 61-63): yaw > +20..+40 deg. r1 early shoulder drive rises with yaw (1.5 -> 3.1) but more gamma1 does NOT help (clean 0.00 at yaw>40 for gamma1 2-3, hurts train).
  Cause: at steep yaw r1 grasps side bar near pot wall with outer finger beside the body (half-width 70); target body half-width 84 -> finger on rim corner.
- SAVED (run 64): /work/edited = /work/best_1 = B (W0 cols 2,9,12 + b0) + new A x1.0 (W2 rows 1,9 + b2[1], b2[9]).
"""
with open('/work/notes.md', 'a') as f: f.write(notes_add)
print('notes updated')
```