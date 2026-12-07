HYPOTHESIS: Robot0's joint controller has about half its damping in the target environment; the policy keeps the two arms in step by issuing commands at or beyond the clip limit and relying on the damping-limited speed, and robot0's descent command (joint 1, held near 3.3 during the reach) is the largest case, so a faster robot0 descends at 1.8 times the training speed, gets ahead of robot1 and strikes its handle while its command is still saturated.

The second version behaves in the network as it did at function level. Joint 1's static command for base commands above 1.15 has a median of 0.98-1.12 (10-90% about 0.74-1.32), its pace is 1.03 in the reach (1.77 before), 1.05 in the approach, 1.09 in the lift and 0.84 in the hold, and its saturated overspeed on target states falls from +0.045 (no edit) and +0.025 (first version) to +0.005 rad/s. On the recorded target states far above the handle, where joint 1 runs at 0.287 rad/s, the command drops from 1.00 to 0.30 and the predicted next speed from 0.284 to 0.209, heading for the training cruise. The two extra units change the other outputs by only 0.022-0.025 rms against the first version, and the total distance from the original network on robot1 and gripper outputs stays at 0.056-0.070. I considered adding the same compression to joints 0, 2 and 6, but for them it would replace a pace error of 20-40% with a spread of about 35% from proxy error, which is no clear gain, so I keep it to joint 1 only. I will now save this version, back it up as best_2, verify the saved tensors (shapes, finite values, reproduction of the checked outputs), compare the three states of the policy on a few early target states, and update the notes.

```python
for n in ['W0', 'b0', 'W1', 'b1', 'W2', 'b2']:
    save_edit(n, W_V2[n].astype(W_orig[n].dtype))
Wchk = current_weights()
ok_shapes = all(Wchk[n].shape == W_orig[n].shape for n in W_orig)
ok_finite = all(np.isfinite(Wchk[n]).all() for n in W_orig)
print('edited:', edited(), '| shapes ok', ok_shapes, '| finite', ok_finite, '| reproduces checked outputs: max diff %.2e' % np.abs(raw_out(Wchk, O_tr[::40])[0] - r2_tr[::40]).max())
os.makedirs('/work/best_2', exist_ok=True)
for f in os.listdir('/work/edited'):
    shutil.copy(os.path.join('/work/edited', f), os.path.join('/work/best_2', f))
print('copied to /work/best_2:', sorted(os.listdir('/work/best_2')))

# how many entries changed per tensor relative to the original
for n in ['W0', 'b0', 'W1', 'b1', 'W2', 'b2']:
    ch = (Wchk[n] != W_orig[n])
    print('%s: %d of %d entries changed' % (n, ch.sum(), ch.size))

# resulting pace by joint and phase with the saved network (static command = output + 2.86 v for robot0 joints)
stat_all = r2_tr[:, :7] + C_DAMP * O_tr[:, 40:47]
v_e = np.clip(VCAP * np.abs(stat_all) / (1 + VCAP * C_DAMP), 0, VCAP); v_t = VTR * np.minimum(np.abs(raw_tr[:, :7]), 1.0)
print('pace by joint with the saved network:')
for nm, m in phases_def:
    print('  %-15s' % nm, np.round(v_e[m].sum(0) / v_t[m].sum(0), 2), ' all joints %.2f' % (v_e[m].sum() / v_t[m].sum()))

# three policies on the same recorded target states: seed 9 (failure), steps 8-24, joint 1 and joint 0 commands
i = 9
print('seed 9 target episode: step | gap cm | v1 | joint-1 cmd original / first / second | joint-0 cmd original / second | gripper0 cmd original / second')
for t in range(8, 26, 2):
    o = tg['obs'][i, t][None]
    a_o = np.clip(raw_out(W_orig, o)[0][0], -1, 1); a_1 = np.clip(raw_out(We, o)[0][0], -1, 1); a_2 = np.clip(raw_out(Wchk, o)[0][0], -1, 1)
    print('%3d | %5.1f | %.3f | %+.2f %+.2f %+.2f | %+.2f %+.2f | %+.2f %+.2f' % (t, o[0, 15] * 100, o[0, 41], a_o[1], a_1[1], a_2[1], a_o[0], a_2[0], a_o[7], a_2[7]))

notes_add = """
## Update after code runs 22-26
- Group swap (run 22): robot0's joint-1 (descent) command is held up most strongly by ROBOT1's state (-1.0 / +1.5 when swapped), so the arms are timed on each other;
  in target states near contact the command is 1.6-1.8 (train 1.2-1.4) because robot0 is ahead. Restoring robot0's cruise speed in the reach matters.
- Under best_1 the pace was 0.8-1.3 for all joints/phases except joint 1 in the reach (1.77; command > 2 in 94% of reach steps) and joint 6 reach (1.41).
- Analytic average-slope linearisation of layer 1 read from layer 0 tracks the true commands (corr 0.92-0.98, joint 1: 0.976 train / 0.969 target), no fitting.
- best_2 (run 25 built, run 26 saved) = best_1 + two more layer-1 units [84, 197] that read the joint-1 proxy and subtract a two-step ramp from row 1
  (starts where the command passes 1.15, amplitude 1.09 each, centres 1.47 / 2.72 in proxy units, width 0.52).
  Joint-1 static command for base commands 1.15-3.5: median 0.98-1.12 (10-90% 0.74-1.32); pace 1.03 / 1.05 / 1.09 / 0.84 (reach/approach/lift/hold);
  joint-1 saturated overspeed on target states +0.045 (none) -> +0.025 (best_1) -> +0.005 (best_2). Other outputs: 0.056 / 0.070 rms from original (train / target).
- Not done on purpose: compression for joints 0, 2, 6 (would swap a 20-40% pace error for ~35% proxy spread).
- Current submission: /work/edited == /work/best_2.
"""
with open('/work/notes.md', 'a') as f:
    f.write(notes_add)
print('notes updated')
```