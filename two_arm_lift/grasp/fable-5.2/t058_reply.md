HYPOTHESIS: In the target environment robot0's gripper closes at half speed, so the finger-velocity signal that holds robot0's arm at the handle while its fingers travel is half as strong; robot0's hand rises before its fingers have clamped handle0, giving high, missed or slipping grasps.

Run 57 shows gripper dithering is not a new target-specific problem: about half the episodes in both environments have three or more open actions before the set-point first reaches 1 (43% in training, 50% in the target), and the span simply doubles from a median of 11 to 23 steps. Seed 53 is a dithering case in both environments. In the target, robot1 clamps and lifts at step 30 while robot0's hand is still 20 to 40 mm from its handle with its fingers stalled, and robot0 then follows upward with open fingers; my edit changes that episode only a little, so I do not count on it being fixed. Across the evidence, the consistent target-only anomaly is robot0 rising before its own clamp, and the edit restores the training command on real target states in all 20 episodes. Robot1's early lift occurred in four target successes where robot0 waited, so I will not add a second, riskier change for it. I will now recompute the edit from the original weights in one clean block, save it, verify it against the backup copy, re-run the key offline checks on the saved weights, and update the notes.

```python
import shutil
# ---- final edit (kind: rescale selected input columns for a physical reason) ----
# robot0's fingers move at half speed in the target env; make the network read 2 x robot0_gripper_qvel (obs 67, 68),
# i.e. the finger speed it was trained on. x' = (2v - mu)/sd = 2x + mu/sd  ->  W0[:,c] *= 2 ; b0 += W0_orig[:,c]*mu[c]/sd[c]
SCALE = 2.0
W0_o = load_original('W0'); b0_o = load_original('b0')
mu_ = np.asarray(NORM['obs_mean']).ravel(); sd_ = np.sqrt(np.asarray(NORM['obs_var']).ravel() + float(np.asarray(NORM['epsilon'])))
W0_f = W0_o.copy(); b0_f = b0_o.copy()
for c in OBS_FIELDS['robot0_gripper_qvel'].indices(119)[0:2] and range(*OBS_FIELDS['robot0_gripper_qvel'].indices(119)):
    W0_f[:, c] = SCALE * W0_o[:, c]
    b0_f = b0_f + W0_o[:, c] * (SCALE - 1.0) * mu_[c] / sd_[c]
print('columns edited:', list(range(*OBS_FIELDS['robot0_gripper_qvel'].indices(119))))
save_edit('W0', W0_f.astype(W0_o.dtype)); save_edit('b0', b0_f.astype(b0_o.dtype))
print('edited():', edited())
print('same as best_1:', np.array_equal(np.load('/work/best_1/W0.npy'), load('W0')), np.array_equal(np.load('/work/best_1/b0.npy'), load('b0')))
print('max |dW0| outside cols 67,68:', np.abs(np.delete(load('W0') - W0_o, [67, 68], axis=1)).max(), '| max |db0|:', np.abs(load('b0') - b0_o).max())
os.makedirs('/work/best_final', exist_ok=True)
for n in ['W0', 'b0']: shutil.copy(f'/work/edited/{n}.npy', f'/work/best_final/{n}.npy')
Wf = current_weights()
# identity check: edited net on observations with halved robot0 finger velocity == original net on the true observations (training data)
Ohalf = obs_tr.reshape(-1, 119).copy(); Ohalf[:, 67:69] *= 0.5
d_id = np.abs(policy_act(Wf, Ohalf) - policy_act({k: load_original(k) for k in NAMES}, obs_tr.reshape(-1, 119))).max()
print('identity check (edited net @ half finger speed vs original net), max |da| over 50000 train states: %.2e' % d_id)
# key check on real target states with the saved weights
l_s = lift0_of(Wf, Stg); c_s = cart_cmd(raw_out(Wf, Stg))[0].mean(0)
print('saved weights, real target travelling/not-risen states (n=%d): r0 cmd xyz %s (train ref %s), lift0>5 share %.2f (orig %.2f, train ref %.2f)' % (len(Stg), np.round(c_s, 1).tolist(), np.round(ref_c0, 1).tolist(), np.mean(l_s > 5), np.mean(lift0_of(W, Stg) > 5), np.mean(lift0_of(W, Strn) > 5)))
notes_add = """
## Runs 41-58 (after restart)
- Edit verified = A2; clip not an issue (train |x|<=8.9, target >clip in 0.02% of steps).
- Train timing (run 52): r0 rise = 0.99*g0f + 7 (3-6 steps AFTER first grasp0). Target: r0 rises BEFORE grasp0 (-1..-8) in 9/17 eps incl. fails 11,56,68,73,79.
  r1 lifts early also in train when it clamps first (median 4.5 steps before g0f, 26 eps, 92% success); in target r1 led by ~10 steps with ~4 deg tilt in seeds 0,1,4,6 -> all success (r0 waited). => r1 early lift tolerated; no extra edit.
- r1 lift not gated by r0 finger state (cf run 47: 14.5 -> 14.0 at x2); patching (48, 50): distributed, mostly r1 own state + r0 jvel/gap.
- REAL target states (r0 at handle, fingers travelling, hand not risen, n=178, all 20 eps): r0 cmd xyz train ref (-24.6,-6.5,-16.9); target orig (-16.0,-2.3,-7.0), lift0>5 22%;
  A2 (-27.4,-7.1,-15.8), 5% (ref 2%); A1.5 12%; A2.5 x-dev 7.3; A-units20 x-dev 5.9; B unchanged gate + 13% gripper flips. A2 works also when r1 already rising (-14.1/-17.1 vs ref -15.2/-19.8).
- Grip0 decisions unchanged by A2 (close share 0.949 -> 0.955). Train env with A2: stronger hold (-38,-9,-22), never early lift -> expect small loss.
- Wait is safe: actual hand drift ~1.5 mm/step during travel; target eps that waited 13-16 steps have contact offsets = train twins. z-offset at contact: train 5-95% -7.5..+17.7; target fails 56,73,79: -12,-17,-11 (hand too high).
- Seed 53: dithering + r1 lifts while r0 not arrived; A2 changes little (not counted as fixed).
- FINAL: A2 re-saved in run 58 (identical to best_1; copy in /work/best_final).
"""
with open('/work/notes.md', 'a') as f: f.write(notes_add)
print('notes updated')
```