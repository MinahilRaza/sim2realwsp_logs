HYPOTHESIS: Two causes: (1) the policy's fast frame-to-frame velocity feedback, passed to the arm by the robot's 0.2 s look-ahead and held for five steps at a time, has a loop gain above 1 and produces the limit cycle; (2) the arm pathway reads the measured body pitch and roll and holds the fingertip 0.03-0.07 m off the goal until the body reaches the commanded pose, which never happens with the body frozen.

The delay stress separates the strengths. At a 0.2 s delay on the training side the saved setting (averaging at 0.5) leaves 3 of 100 rollouts oscillating, all at far-extended goals and only just above the speed threshold (0.20-0.28 m/s), while averaging at 0.35 or 0.25 and velocity 0 leave none (99 of 100 each); the original fails 51. On the robot side every strength tolerates 0.1 and 0.2 s of extra dead time (96-99 of 100, at most one oscillating), and there the saved 0.5 is as good as any. A 0.3 s delay on the training side, beyond the training range, breaks all of them to some degree, including velocity 0, which points to the simulated joints' light damping and not to the velocity pathway. Since residual oscillation is the failure that would cost every goal, while a slightly slower approach costs nothing within 8 s, I lean toward 0.35 for the extra margin. Before changing the saved edit I will compare 0.5 and 0.35 side by side on the main tests: settling time and reach fidelity, the robot-side condition list, the chain of four goals, and the 20 recorded initial states.

```python
W35 = edit_body_route(edit_vel_average(Wn, 0.35), 0.8, 0.8)
t0 = time.time()
ref_tr = sim_train_batch2(Wn, TGT_tr, Q0_tr, AH0_tr, F1_tr, noise=False)
print(f'{"":14s} | training-side: succ, settle p50/p90 (s), dist-profile deviation p50/p90/max (m) | robot-side succ ideal/play, settle p50/p90 (s)')
for name, Wv in [('avg x0.5', Wsaved), ('avg x0.35', W35)]:
    a = sim_train_batch2(Wv, TGT_tr, Q0_tr, AH0_tr, F1_tr, noise=False); sa = settle_time(a); dev = np.abs(a['dist'][:150] - ref_tr['dist'][:150]).max(0)
    b = sim_target_batch(Wv, TGT_tr, Q0_tr, AH0_tr); sb = settle_time(b); c = sim_target_batch(Wv, TGT_tr, Q0_tr, AH0_tr, play=(0, 0.012, 0, 0, 0, 0))
    an = sim_train_batch2(Wv, TGT_tr, Q0_tr, AH0_tr, F1_tr)
    print(f'{name:14s} | {an["ok"].sum():3d}  {np.nanmedian(sa):.2f}/{np.nanpercentile(sa, 90):.2f}  {np.median(dev):.3f}/{np.percentile(dev, 90):.3f}/{dev.max():.3f} | {b["ok"].sum():3d}/{c["ok"].sum():3d}  {np.nanmedian(sb):.2f}/{np.nanpercentile(sb, 90):.2f}')
print('avg x0.35 + routing 0.8, robot-side loop, 100 goals, varied conditions:')
for cn, kw in [('nominal', {}), ('dead x2', dict(dead=2*DEAD)), ('send every 3', dict(send_every=3)), ('send every 8', dict(send_every=8)), ('traj 0.1 s', dict(traj_D=0.1)), ('traj 0.35 s', dict(traj_D=0.35)),
               ('look-ahead 0', dict(look=0.0)), ('look-ahead 0.35', dict(look=0.35)), ('loop 30 ms', dict(dt_norm=0.030, dt_send=0.040)), ('noise 3x', dict(noise=(0.015, 0.15))),
               ('play all 0.01', dict(play=(0.01,)*6)), ('gate off+noise+dead x2', dict(gate_on=False, noise=(0.005, 0.05), dead=2*DEAD))]:
    r = sim_target_batch(W35, TGT_tr, Q0_tr, AH0_tr, **kw)
    print(f'  {cn:24s} success {r["ok"].sum():3d}/100 | dist p50 {np.median(r["dfin"]):.3f} | oscillating {(r["vmax"] > 0.2).sum():3d} | latched {r["latched"].sum():3d}')
r = sim_target_batch(W35, TGT_new, Q0_tr, AH0_tr); report('  shifted goals', r); r = sim_target_batch(W35, TGT_tr, Q0_tr[perm], AH0_tr[perm]); report('  shuffled start poses', r)
run_chain(W35, label='avg x0.35 ideal'); run_chain(W35, play=(0, 0.012, 0, 0, 0, 0), label='avg x0.35 play'); run_chain(W35, noise=(0.005, 0.05), label='avg x0.35 noise')
ok20 = [[tail_metrics(sim_target(W35, **start_from_log(k), play=play))['ok'] for play in [(0,)*6, (0, 0.012, 0, 0, 0, 0)]] for k in range(20)]
print('  20 recorded initial states: successes ideal %d/20, play %d/20' % (np.sum([o[0] for o in ok20]), np.sum([o[1] for o in ok20])))
print('time %.0f s' % (time.time() - t0))
```