HYPOTHESIS: Two causes: (1) the policy's fast frame-to-frame velocity feedback, passed to the arm by the robot's 0.2 s look-ahead and held for five steps at a time, has a loop gain above 1 and produces the limit cycle; (2) the arm pathway reads the measured body pitch and roll and holds the fingertip 0.03-0.07 m off the goal until the body reaches the commanded pose, which never happens with the body frozen.

Side by side, averaging at 0.35 matches 0.5 on every robot-side test: 99 of 100 with none oscillating under all twelve varied conditions, 97 on shifted goals, 99 with shuffled start poses, the chain of four goals settled in all three variants, and 20 of 20 recorded initial states in both arm variants. Its cost is small: median settling time 1.78 s against 1.72 s on the training side and 1.88 s against 1.86 s on the robot side, and a somewhat larger departure from the original approach (90th percentile 0.089 m against 0.068 m). Its benefit is the clean result at the 0.2 s training delay and a larger distance from the onset of oscillation in the robot-side model (onset near 1.5, so a factor of about 4 instead of 3). I will therefore replace the saved edit with the 0.35 version, written out explicitly from the original weights again. The checks on the reloaded weights are the same as before: static hold errors of about 0.033, 0.018, 0.009 and 0.008 m; fast-band action reduction of at least 3 on a2-a5; 99 of 100 on the robot side and at least 94 on the training side, plus no oscillation at the 0.2 s training delay.

```python
W0_orig = np.asarray(load_original('W0'), dtype=np.float64)
W0_new = W0_orig.copy()
# (1) velocity reading: each arm joint velocity (frame offsets 7..12) and tip velocity (offsets 20..22) is read as S_VEL * mean over the 6 history frames
S_VEL = 0.35
for off in list(range(7, 13)) + [20, 21, 22]:
    cols = [12 + 23*h + off for h in range(6)]
    W0_new[:, cols] = S_VEL * W0_orig[:, cols].sum(axis=1, keepdims=True) / 6.0
# (2) body routing: body pitch (obs 9, gravity x = obs 6) and roll (obs 10, gravity y = obs 7 with opposite sign) are additionally read
#     from the policy's own pitch / roll commands (outputs 6, 7), averaged over the 10 action-history slots; 0.18 and 0.20 rad per unit command
KAPPA = 0.8
d_pitch = 0.18 * (W0_orig[:, 9] + W0_orig[:, 6]); d_roll = 0.20 * (W0_orig[:, 10] - W0_orig[:, 7])
for l in range(10):
    W0_new[:, 150 + 9*l + 6] += KAPPA * d_pitch / 10.0
    W0_new[:, 150 + 9*l + 7] += KAPPA * d_roll / 10.0
print('same as tested candidate (avg x0.35 + routing 0.8):', np.abs(W0_new - W35['W0']).max())
save_edit('W0', W0_new.astype(load_original('W0').dtype))
Wsaved = {k: np.asarray(v, dtype=np.float64) for k, v in current_weights().items()}
print('edited tensors:', edited(), '| max |saved - intended| %.2e | others unchanged: %s | shape %s dtype %s' % (np.abs(Wsaved['W0'] - W0_new).max(),
      all(np.array_equal(np.asarray(current_weights()[k]), np.asarray(load_original(k))) for k in NAMES if k != 'W0'), np.asarray(load('W0')).shape, np.asarray(load('W0')).dtype))
t0 = time.time()
print('static hold error, four target goals:', [round(float(np.linalg.norm(fixed_point(Wsaved, HOLD[k]['tgt'], HOLD[k]['q'], HOLD[k]['a'], f1x=HOLD[k]['f1x'])[2])), 3) for k in range(4)])
Qs, As, Es, rs = fixed_point_batch(Wsaved, TGT, Q0, A0, F1); ds = np.linalg.norm(Es, axis=1)
print(f'static hold error over 99 training goals: p50 {np.median(ds):.3f} p90 {np.percentile(ds, 90):.3f}; <0.05: {(ds < 0.05).sum()}, <0.02: {(ds < 0.02).sum()}')
_ = reduction_fast([('saved edit', Wsaved)])
report('robot-side, saved (ideal)', sim_target_batch(Wsaved, TGT_tr, Q0_tr, AH0_tr)); report('robot-side, saved (play)', sim_target_batch(Wsaved, TGT_tr, Q0_tr, AH0_tr, play=(0, 0.012, 0, 0, 0, 0)))
for dsteps in [2, 10]:
    a = sim_train_batch2(Wsaved, TGT_tr, Q0_tr, AH0_tr, F1_tr, delay=dsteps); print(f'training-side model, delay {dsteps*0.02:.2f} s, saved: success {a["ok"].sum()}/100, oscillating {(a["vmax"] > 0.2).sum()}, latched {a["latched"].sum()}')
import shutil; shutil.copytree('/work/edited', '/work/best_2', dirs_exist_ok=True)
with open('/work/notes.md', 'a') as f:
    f.write("""
## Runs 49-55  (FINAL EDIT RE-SAVED in run 55 with velocity strength 0.35; copy in /work/best_2; previous 0.5 version in /work/best_1)
- One-feature-at-a-time on robot path, ORIGINAL policy (oscillating of 100, ideal/play): full path 95/93; no look-ahead 0/0; send every
  step (look-ahead kept) 19/0; 10 Hz no look-ahead traj 0.1 s 69/25. => look-ahead + 10 Hz hold is the destabiliser; 0.2 s trajectory smooths.
- Goal 0 on robot is 0.987 m from shoulder, straight arm reaches ~0.974 m (1.3 cm out of reach). Saved policy predicted 0.031-0.041 (orig 0.072-0.078).
  Predicted hold errors for recorded rollouts: goal1 0.015, goal2 0.008, goal3 0.008.
- Both pathways are distributed over first-layer units (top 10 units 9-15%, top 100 ~50-64%) -> edit at input-column level.
- Reach clearance (training-side model): distance to body unchanged; tip min height 0.169 vs 0.214 (reaches low goals now).
- Delay sweep training-side (succ): original 95/94/93/45 at 0/0.04/0.1/0.2 s; avg x0.5: 99/99/99/96 (3 osc at 0.2 s); avg x0.35: 99 at 0.2 s (0 osc).
  Robot-side extra dead time +0.1/+0.2 s: all strengths 96-99.
- avg x0.35 vs x0.5: same robot-side results everywhere; settle 1.78 vs 1.72 s (train), 1.88 vs 1.86 s (robot). Chose 0.35 for margin.
- FINAL: W0 only. S_VEL = 0.35 (frame-mean of arm_qd offsets 7..12 and tip_vel offsets 20..22), KAPPA = 0.8 routing of a6/a7 history
  into pitch (obs 9 + obs 6) and roll (obs 10 - obs 7) columns, /10 per slot.
""")
print('copied to /work/best_2; time %.0f s' % (time.time() - t0))
```