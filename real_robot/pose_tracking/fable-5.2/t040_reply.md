HYPOTHESIS: Two causes: (1) the policy's fast frame-to-frame velocity feedback has a loop gain well above 1 once the robot's 0.2 s look-ahead at 10 Hz passes fast action changes to the arm, producing the limit cycle; (2) the arm pathway reads the measured body pitch and roll and holds the fingertip 0.03-0.07 m off the goal until the body reaches the commanded pose, which never happens with the body frozen.

The comparison in both models shows several things. On the training side every candidate keeps or improves the recorded level: 94 for the original, 94-95 for the velocity edits, and 99 with the body routing, which also raises hold-gate latches from 18 to about 86. On the robot side, scaling only the joint velocity columns (7-16 of 100) or only the tip velocity columns (53-56) does not stop the oscillation, so both velocity groups carry it. The surprise is that averaging the velocity reading over the six frames, with its full strength for slow motion kept, stops the oscillation as completely as scaling to 0.1 (96 of 100, none oscillating). That suggests the damaging part is the frame-to-frame differencing of velocity, not the velocity feedback as a whole. To choose between scaling and averaging I need their margins. Next I will inspect how the policy weights velocity across the six frames, and find for each family the strength at which the pessimistic loop starts to oscillate (averaging at 1.5, 2, 3 and 4 times strength; scaling at 0.15 and 0.2), under nominal timing and with doubled dead time.

```python
# per-frame structure of the velocity reading at a hold point (goal 1): gain from each frame's velocity to selected joint targets
Jp = FP[1]['J']; Jk = FP[1]['Jk']
print('Per-frame gain (frames hist0..hist5, oldest first), direct path, in rad of joint target per rad/s; sum over frames = slow-motion gain')
for (row, col, lab) in [(5, 5, 'wr1 target <- wr1 vel'), (5, 3, 'wr1 target <- el1 vel'), (2, 2, 'el0 target <- el0 vel'), (3, 3, 'el1 target <- el1 vel'), (1, 1, 'sh1 target <- sh1 vel'), (4, 4, 'wr0 target <- wr0 vel')]:
    g = np.array([HALF[row]*Jp[row, fidx(h, 'qd')[col]] for h in range(6)])
    print(f'  {lab:24s} {g.round(3)}  sum {g.sum():+.3f}  sum|.| {np.abs(g).sum():.3f}')
for (row, ax, lab) in [(2, 2, 'el0 target <- tip vel z'), (5, 1, 'wr1 target <- tip vel y'), (1, 0, 'sh1 target <- tip vel x')]:
    g = np.array([HALF[row]*Jp[row, fidx(h, 'tv')[ax]] for h in range(6)])
    print(f'  {lab:24s} {g.round(3)}  sum {g.sum():+.3f}  sum|.| {np.abs(g).sum():.3f}')
allg = np.array([[HALF[:, None]*Jp[:6, np.r_[fidx(h, 'qd')[:6], fidx(h, 'tv')]]] for h in range(6)])[:, 0]     # [6 frames, 6 targets, 9 vel inputs]
print('  over all (target, velocity input) pairs: mean |sum over frames| %.3f   mean sum over frames of |.| %.3f   ratio %.2f' % (np.abs(allg.sum(0)).mean(), np.abs(allg).sum(0).mean(), np.abs(allg).sum(0).mean()/np.abs(allg.sum(0)).mean()))

print('\nMargin scan in the pessimistic robot-side loop (100 goals): number still oscillating / successes')
t0 = time.time()
scan = [('A scale 0.15', scale_cols(Wn, VEL_COLS, 0.15)), ('A scale 0.2', scale_cols(Wn, VEL_COLS, 0.2)),
        ('C average x1', edit_vel_average(Wn, 1.0)), ('C average x1.5', edit_vel_average(Wn, 1.5)), ('C average x2', edit_vel_average(Wn, 2.0)), ('C average x3', edit_vel_average(Wn, 3.0))]
for name, Wv in scan:
    out = []
    for cn, kw in [('nominal', {}), ('dead x2', dict(dead=2*DEAD)), ('sh1 play', dict(play=(0, 0.012, 0, 0, 0, 0)))]:
        r = sim_target_batch(Wv, TGT_tr, Q0_tr, AH0_tr, **kw); out.append(f'{cn}: osc {(r["vmax"] > 0.2).sum():3d} succ {r["ok"].sum():3d}')
    print(f'  {name:16s} | ' + ' | '.join(out))
print('time %.0f s' % (time.time() - t0))
```