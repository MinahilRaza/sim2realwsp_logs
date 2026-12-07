HYPOTHESIS: The target environment makes the arm about 0.71x as fast (joint stiffness roughly halved with critical damping, i.e. the training arm slowed in time by 0.71) and delays every action by two control steps; the policy's decisions depend on the joint speed it reads, so the slower arm produces premature gripper closing and sustained finger oscillation during the approach, which knocks the carton over or gives a bad grasp in most failed episodes; the dead time adds small oscillations but is not the main cause.

The emulation generalises the mechanism beyond the 20 recorded target starts: when each of the 100 training approaches is shown with joint velocity multiplied by 0.71, the original network's close-command share rises from 0.18 to 0.62 on average, in every one of the 100 episodes and in all four regions of the start bin (shifts of +0.50 to +1.08), and the edited network on those emulated states reproduces the original training commands to 5e-7. So the fault and its correction do not depend on particular initial states. The part I can predict least is the gripper's closing under the dead time once the trigger is right, because in training the closing is often gradual and regulated by rapid on/off switching. I will quantify that on the training rollouts: the number of steps from the start of closing to the grasp, the number of sign changes of the gripper command in that interval, and how fast the command rises once the fingers start to close. Episodes with a quick, monotone closing should transfer cleanly to the delayed environment; long, heavily switched closings are where the dead time could still cause finger bounces, and their share tells me how much residual risk to expect.

```python
rows = []
for e in range(100):
    g = tr['phase_first_step'][e, 1]
    if g < 20: continue
    f = obs_tr[e, :, 60]
    # start of closing: last time before grasp that the finger was above 0.0385
    above = np.nonzero(f[:g] > 0.0385)[0]
    if len(above) == 0: continue
    t0 = above[-1]
    a7 = bt_all[e, t0:g + 1, 7]
    flips = int((np.sign(a7[1:]) != np.sign(a7[:-1])).sum())
    # largest re-opening during the closing (finger rising after having fallen)
    seg = f[t0:g + 1]; runmin = np.minimum.accumulate(seg); reopen = float((seg - runmin).max())
    rows.append((e, t0, g, g - t0, flips, (a7 > 0).mean(), reopen, int(tr['success'][e]), obs_tr[e, t0, M2E][2], obs_tr[e, g, M2E][2]))
R = np.array(rows)
print('training closings: n =', len(R))
print('  duration (steps from last fully-open finger to grasp): percentiles 10/25/50/75/90:', np.percentile(R[:, 3], [10, 25, 50, 75, 90]))
print('  command sign changes during closing: percentiles 10/25/50/75/90:', np.percentile(R[:, 4], [10, 25, 50, 75, 90]))
print('  close-command share during closing: median', np.round(np.median(R[:, 5]), 2))
print('  largest finger re-opening during closing (m): percentiles 50/75/90:', np.round(np.percentile(R[:, 6], [50, 75, 90]), 4))
quick = R[:, 3] <= 9
print(f'  quick closings (<= 9 steps): {quick.mean():.2f} of episodes; success among quick {R[quick, 7].mean():.2f}, among slow {R[~quick, 7].mean():.2f}')
print('  carton z in gripper frame at start of closing: median', np.round(np.median(R[:, 8]), 3), ' at grasp:', np.round(np.median(R[:, 9]), 3), '| quick:', np.round(np.median(R[quick, 8]), 3), ' slow:', np.round(np.median(R[~quick, 8]), 3))
# same statistics for recorded target grasps that later lifted
rows_t = []
for e in range(20):
    g = tg['phase_first_step'][e, 1]
    if g < 20 or tg['phase_first_step'][e, 2] < 0: continue
    f = obs_tg[e, :, 60]; above = np.nonzero(f[:g] > 0.0385)[0]
    if len(above) == 0: continue
    t0 = above[-1]; seg = f[t0:g + 1]; runmin = np.minimum.accumulate(seg)
    rows_t.append((e, t0, g, g - t0, float((seg - runmin).max()), obs_tg[e, t0, M2E][2]))
print('target (recorded, grasps that lifted): ep, closing start, grasp, duration, largest re-opening, carton z at start')
for r in rows_t: print('   ', r[0], r[1], r[2], r[3], round(r[4], 4), round(float(r[5]), 3))
# example of a slow training closing
e_slow = int(R[~quick][np.argsort(R[~quick, 3])[len(R[~quick]) // 2], 0])
t0 = int(R[R[:, 0] == e_slow][0, 1]); g = int(R[R[:, 0] == e_slow][0, 2])
print(f'\nexample slow training closing, episode {e_slow}: steps {t0}..{g}')
print('  finger :', np.round(obs_tr[e_slow, t0:g + 1, 60], 4))
print('  a7     :', np.round(bt_all[e_slow, t0:g + 1, 7], 1))
print('  z_rel  :', np.round(obs_tr[e_slow, t0:g + 1, M2E][:, 2], 3))
```