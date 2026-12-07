HYPOTHESIS: The target environment makes the arm about 0.71x as fast (the joint controller behaves like the training one slowed in time by 0.71) and delays every action by two control steps; the policy's decisions depend on the joint speed it reads, so the slower arm produces premature gripper closing and sustained finger oscillation during the approach, which knocks the carton over or gives a bad grasp in most failed episodes; the dead time adds small oscillations but is not the main cause.

The first-steps check gives a more nuanced picture than a simple "trigger removed". In 13 of 20 episodes the edited network says "open" at the step where the recorded run issued its first close command, but early close commands remain in about 60% of episodes, the same share as in training (65%): the policy by design sits near its switching threshold during the first 10-15 training steps, when it brakes the initial finger opening. What differs is what happens afterwards: with the corrected reading the command on the recorded states becomes clearly negative from about step 30 (0-6% close commands at steps 25-60, against 19-28% recorded), so an early finger dip should die out well before the hand reaches the carton (step 60 or later), instead of persisting. Some episodes also issue close commands at steps 1-2 simply because nothing has moved yet during the dead time; those act on fingers that are still nearly closed and are harmless. I am now saving the velocity-reading edit as the current best (W0 columns 35-41 divided by 0.71 and the matching b0 term), verifying the saved tensors reproduce the checked outputs, copying them to /work/best_1, and writing the notes file.

```python
import os, shutil
ALPHA = 0.71
W_orig = {n: load_original(n) for n in NAMES}
W_best = make_velread(W_orig, ALPHA)
save_edit('W0', W_best['W0'].astype(W_orig['W0'].dtype))
save_edit('b0', W_best['b0'].astype(W_orig['b0'].dtype))
print('edited tensors:', edited())
Wc = current_weights()
chk = np.abs(policy_forward(Wc, obs_tg.reshape(-1, 64))[5] - policy_forward(W_orig, Xread(obs_tg.reshape(-1, 64), ALPHA))[5]).max()
print('saved edit reproduces "joint velocity / 0.71" counterfactual: max abs diff', chk)
print('changed entries: W0 columns', np.nonzero(np.abs(Wc['W0'] - W_orig['W0']).max(0) > 0)[0], ' b0 changed units:', int((np.abs(Wc['b0'] - W_orig['b0']) > 0).sum()),
      ' max |db0|', float(np.abs(Wc['b0'] - W_orig['b0']).max()))
for n in ('W1', 'b1', 'W2', 'b2'):
    assert np.array_equal(Wc[n], W_orig[n])
os.makedirs('/work/best_1', exist_ok=True)
for f in os.listdir('/work/edited'):
    shutil.copy(os.path.join('/work/edited', f), os.path.join('/work/best_1', f))
print('copied to /work/best_1:', os.listdir('/work/best_1'))

notes = """# NOTES (policy repair, milk carton pick-place, target environment)

## Diagnosis (runs 1-9)
- Target success 11/20 (55%) vs training 86/100; every phase later (grasp median step 140 vs 80).
- Actuation changed, observations consistent (joint_vel matches finite differences, FK matches at lag 0):
  * dead time of exactly 2 control steps on all 8 action channels (impulse response lags 0,1 = 0; fingers shifted by 2 steps, same finger speed)
  * arm softer: one-step model fit kp 21.7, kd 9.65 (critically damped) at delay 2, vs kp 48, kd 14.7 at delay 0 in training.
    Saturated joint speed 0.0057 vs 0.0080 rad/step = 0.70-0.72 for all joints. Equivalent to training arm slowed in time by 0.71.
- Failure mechanism: fingers flap (0.02-0.038 m) during the approach from step ~5 on; hand arrives with half-closed fingers,
  carton knocked over / bad grasp (eps 1,2,9,10,16,18). Eps 5,19 fail in training too; ep 13 carry edge case (x=0.20).

## Localisation (runs 10-16, 20-26)
- Gripper command is kept negative (open) during approach by joint velocity (joints 1,3,5,6 negative weights, joint 4 positive).
  Matched target/training approach states (505 pairs): swapping in training joint_vel -> a7 median -0.31 -> -1.01, close share 28% -> 0%.
  Dividing target joint_vel by 0.71 -> close share 3% (training 10%). Positions/poses swaps do nothing.
- At release after lift, target joint velocities / 0.71 equal training velocities joint by joint.
- Start-of-episode slowed-time pairs (train step s vs target step 2+s/0.71, fingers set equal): gripper shift +0.44 -> +0.06 with vel/0.71;
  arm pre-clip diff 0.334 -> 0.211. Rescaling joint_acc too does not help (0.218-0.230) -> leave acc.

## Dead time: anticipation tests (runs 19, 27, 30)
- Position-type inputs change only 0.02-0.03 normalised units in 2 steps; advancing them by v*tau (exact kinematic model) leaves the
  mismatch to the reference action at t+2 unchanged (arm 0.329 -> 0.330; gripper sign agreement 0.816 -> 0.826).
- Fast inputs (joint_vel 0.62, joint_acc 0.82, finger vel 1.67 normalised change in 2 steps) not predictable from one observation
  (2-step autocorr of acc -0.18..0, finger vel 0.35). v+c*acc, shrinking acc / finger vel, finger lead: all within 0.02 of baseline.
- Hand high-frequency jitter in target is not larger than in training (1-2 mm) -> arm oscillation from dead time is small in position.

## Candidate comparison (run 30; forward passes only)
edit | start grip shift | start arm diff | target approach close share | hold open share | release shift | train pre-grasp close share
original 0.441 | 0.334 | 0.305 | 0.034 | 0 | 0.862
A1 vel/0.71 0.063 | 0.211 | 0.129 | 0.029 | +1 | 0.661   (0.65 and 0.78 similar)
A2 grip bias -0.45 / -0.9: fixes sign only, hold open share 0.067 / 0.237, release 3-5.5 steps early
A3 anticipate 2 steps (W0 vel columns += tau*J): 0.448 | 0.323 | 0.337 -> no effect
A4 arm gain x1.41: 0.441 | 1.060 | 0.305 -> no effect on cue, arm worse

## Current best = /work/best_1 (saved run 33)
W0[:, 35:42] /= 0.71 ; b0 += W0_orig[:, 35:42] @ (mean_v/std_v * (1/0.71 - 1)).  Kind: input-reading rescale (physical: arm 0.71x speed).
Training side effect: actions change 0.04-0.09 on training states; closing before grasp slightly later (86% -> 66% close share).
"""
with open('/work/notes.md', 'w') as f:
    f.write(notes)
print('notes written,', len(notes), 'chars')
```