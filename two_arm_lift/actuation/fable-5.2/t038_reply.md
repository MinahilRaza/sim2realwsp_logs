HYPOTHESIS: Robot0's joint controller has about half its damping in the target environment; the policy keeps the two arms in step by issuing commands at or beyond the clip limit and relying on the damping-limited speed, and its own velocity feedback was tuned for the stronger damping, so in the target robot0 runs ahead of robot1, strikes its handle while its descent command is still saturated, and its velocity loop is close to sustained oscillation.

The fourth version combines the properties I wanted. With the actual network the velocity loop of the edited target has a spectral radius of 0.48-0.49 (median) and 0.64-0.67 (95th percentile), no state above 1.0 and at most 0.1% above 0.9, with the most negative eigenvalue at -0.60 (5th percentile on training states) against -0.53 in training. The same analysis gives the clearest evidence so far for why the unedited policy fails: in the target its velocity loop exceeds a radius of 0.9 in 16-17% of states and 1.0 in 4-5% of states, on both data sets, whereas in training those shares are 0.4% and 0. The pace is 1.08, 1.08, 1.16 and 0.97, joint 1's over-limit descent command is compressed to a median of 1.02, the saturated overspeed on target states is +0.0068 against +0.0176, and the hold commands of joints 2 and 3 are 7-9% lower, which I accept for the loop margin. I will save this version as the submission, back it up as best_4, verify the saved tensors, check joint 1's command on the 100 initial states (the very first step of each episode, where the descent starts), and update the notes.

```python
for n in ['W0', 'b0', 'W1', 'b1', 'W2', 'b2']:
    save_edit(n, W_V4[n].astype(W_orig[n].dtype))
Wchk = current_weights()
print('edited:', edited(), '| shapes ok', all(Wchk[n].shape == W_orig[n].shape for n in W_orig), '| finite', all(np.isfinite(Wchk[n]).all() for n in W_orig),
      '| reproduces checked outputs: max diff %.2e' % np.abs(raw_out(Wchk, O_tr[::40])[0] - r4_tr[::40]).max())
os.makedirs('/work/best_4', exist_ok=True)
for f in os.listdir('/work/edited'):
    shutil.copy(os.path.join('/work/edited', f), os.path.join('/work/best_4', f))
print('copied to /work/best_4:', sorted(os.listdir('/work/best_4')))
print('not a pure rescale of any tensor: ratio spread (std of edited/original over nonzero entries):',
      {n: float(np.std((Wchk[n] / W_orig[n])[np.abs(W_orig[n]) > 1e-9])) for n in ['W0', 'b0', 'W1', 'b1', 'W2', 'b2']})

# first step of each of the 100 training episodes (same distribution of initial states as the target test)
o0 = tr['obs'][:, 0]; a_o0 = np.clip(raw_out(W_orig, o0)[0], -1, 1); raw_e0 = raw_out(Wchk, o0)[0]; a_e0 = np.clip(raw_e0, -1, 1)
print('initial states: joint-1 raw original median %.2f (10-90%% %.2f..%.2f) -> edited output median %.2f (10-90%% %.2f..%.2f)' % (
    np.median(raw_out(W_orig, o0)[0][:, 1]), *np.percentile(raw_out(W_orig, o0)[0][:, 1], [10, 90]), np.median(raw_e0[:, 1]), *np.percentile(raw_e0[:, 1], [10, 90])))
print('initial states: mean |change| of executed action per output:', np.round(np.abs(a_e0 - a_o0).mean(0), 3))
print('initial states: gripper commands original vs edited (mean): robot0 %.2f -> %.2f, robot1 %.2f -> %.2f ; sign agreement %.2f / %.2f' % (
    a_o0[:, 7].mean(), a_e0[:, 7].mean(), a_o0[:, 15].mean(), a_e0[:, 15].mean(), (np.sign(a_o0[:, 7]) == np.sign(a_e0[:, 7])).mean(), (np.sign(a_o0[:, 15]) == np.sign(a_e0[:, 15])).mean()))

# joint 1 over the reach on training states: edited output vs the value that reproduces the training cruise (0.556 at v = 0.155)
mr = (T_tr >= 6) & (T_tr < 22)
print('training reach states (steps 6-21): joint-1 speed median %.3f, edited command median %.2f (10-90%% %.2f..%.2f) ; command that holds the training cruise speed under target dynamics: %.2f' % (
    np.median(O_tr[mr, 41]), np.median(np.clip(r4_tr[mr, 1], -1, 1)), *np.percentile(np.clip(r4_tr[mr, 1], -1, 1), [10, 90]), 0.159 * (1 - al2) / be2))

notes_add = """
## Update after code runs 35-38
- Velocity-loop eigenvalues (v_next = carry-over*v + response*J*v with the policy's own velocity Jacobian J, 3000 train + 1500 target states):
  training: spectral radius median 0.58, 95% 0.76, share>0.9 0.4%, share>1 0 ; target unedited: 0.79, 0.99, 16-17% >0.9, 4-5% >1.0 (near-unstable = oscillation).
- Constants compared on margins + pace (run 36): exact (0.856,1.93) = training loop, pace 1.23/1.23/1.32/1.15 ; (0.856,2.86) shift -0.095, pace 1.08/1.08/1.17/1.00 ;
  static gain 1.0 with 3.93 on joints 2,3 (best_3) had 0.8% of states >1.0 and 5th pct -0.81 -> dropped. Hold torque deficit with 0.856 is 7-9% (clipping), ~1 cm at handle0.
- best_4 (run 37 built, run 38 saved) = CURRENT SUBMISSION:
  layer0 velocity units [7,124,171,88,20,41,13]; layer1 velocity units [150,155,71,203,224,70,197]; joint-1 compression units [254,74];
  rows 0-6 of W2/b2 x 0.856; velocity term -2.86 per rad/s on each robot0 joint (W2[j,u1_j] = -5.72 with h = tanh(tanh(v_j/2)));
  joint-1 compression: proxy = analytic average-slope linearisation, calibration 1.018*raw-0.343, cap 1.15, centres 1.477/2.776, width 0.541, amplitude 1.091.
  With the actual network: target loop radius median 0.48-0.49, 95% 0.64-0.67, none >1.0; pace 1.08/1.08/1.16/0.97; joint-1 over-limit static cmd median 1.02;
  saturated overspeed on target states +0.0068 (unedited +0.0176); unsat mismatch 0.0081 train / 0.0103 target (unedited 0.0109 / 0.0161);
  gripper / robot1 action change 0.03-0.09 rms by phase.
"""
with open('/work/notes.md', 'a') as f:
    f.write(notes_add)
print('notes updated')
```