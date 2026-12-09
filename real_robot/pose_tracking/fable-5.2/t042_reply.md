HYPOTHESIS: Two causes: (1) the policy's fast frame-to-frame velocity feedback has a loop gain well above 1 once the robot's 0.2 s look-ahead at 10 Hz passes fast action changes to the arm, producing the limit cycle; (2) the arm pathway reads the measured body pitch and roll and holds the fingertip 0.03-0.07 m off the goal until the body reaches the commanded pose, which never happens with the body frozen.

The sign control supports the routing causally: strength -0.8 raises the static hold error to a median of 0.064 m (25 of 99 goals below 0.05 m), strength 0 gives 0.034 m and +0.8 gives 0.011 m. Among the final candidates all reach 99 of 100 in both models, but they differ in how much of the learned reach they keep. Averaging the velocity reading at half strength settles fastest among those with a comfortable margin (median 1.72 s on the training side, 1.86 s on the robot side, against 1.82 s for the original) and stays closest to the original approach (distance-profile deviation median 0.043 m, maximum 0.12 m). Scaling to 0.1 or 0 settles slower (1.92-2.08 s) and departs up to 0.34-0.38 m in a few reaches, which is a risk I cannot check for contacts. So I now prefer frame-averaging at half strength plus body routing at 0.8, with a margin of about 3 in the oscillation-prone model. Before saving it I will stress it: the same list of varied conditions as before, goals paired with other rollouts' start poses, and the recorded initial states of all 20 target rollouts, where the arm starts in motion.

```python
WF2 = edit_body_route(edit_vel_average(Wn, 0.5), 0.8, 0.8)
t0 = time.time()
print('F2 (velocity frame-average x0.5 + body routing 0.8): robot-side loop, 100 goals, varied conditions')
conds = [('nominal', {}), ('dead x2', dict(dead=2*DEAD)), ('dead +0.06 s', dict(dead=DEAD + 0.06)), ('send every 3', dict(send_every=3)), ('send every 8', dict(send_every=8)),
         ('traj 0.1 s', dict(traj_D=0.1)), ('traj 0.35 s', dict(traj_D=0.35)), ('look-ahead 0', dict(look=0.0)), ('look-ahead 0.35', dict(look=0.35)),
         ('loop 30 ms', dict(dt_norm=0.030, dt_send=0.040)), ('noise train', dict(noise=(0.005, 0.05))), ('noise 3x', dict(noise=(0.015, 0.15))),
         ('play sh1 0.012', dict(play=(0, 0.012, 0, 0, 0, 0))), ('play all 0.01', dict(play=(0.01,)*6)), ('gate off', dict(gate_on=False)),
         ('gate off+noise+dead x2', dict(gate_on=False, noise=(0.005, 0.05), dead=2*DEAD)), ('f1x open 0.3 rad', dict(f1x=-0.3))]
for cn, kw in conds:
    r = sim_target_batch(WF2, TGT_tr, Q0_tr, AH0_tr, **kw)
    print(f'  {cn:24s} success {r["ok"].sum():3d}/100 | dist p50 {np.median(r["dfin"]):.3f} p90 {np.percentile(r["dfin"], 90):.3f} | oscillating {(r["vmax"] > 0.2).sum():3d} | dist>0.05 {(r["dmax"] > 0.05).sum():3d} | latched {r["latched"].sum():3d}')
# goals paired with other start poses
rng = np.random.default_rng(1); perm = rng.permutation(100)
r = sim_target_batch(WF2, TGT_tr, Q0_tr[perm], AH0_tr[perm]); r0 = sim_target_batch(Wn, TGT_tr, Q0_tr[perm], AH0_tr[perm])
print(f'  shuffled start poses     success {r["ok"].sum():3d}/100 (original policy: {r0["ok"].sum()}) | dist p50 {np.median(r["dfin"]):.3f} | oscillating {(r["vmax"] > 0.2).sum()} | dist>0.05 {(r["dmax"] > 0.05).sum()}')
bad = np.where(~r['ok'])[0]; print('  failing goals in shuffled test:', [(int(i), np.round(R['goal'][i], 2).tolist(), round(float(r['dfin'][i]), 3)) for i in bad])
print('time %.0f s' % (time.time() - t0))

print('\nF2 from the recorded initial states of all 20 target rollouts (arm in motion), single-rollout loop, ideal shoulder / sh1 play: last 1 s of 8 s')
for k in range(20):
    outs = []
    for play in [(0,)*6, (0, 0.012, 0, 0, 0, 0)]:
        m = tail_metrics(sim_target(WF2, **start_from_log(k), play=play)); outs.append(f'd {m["dmean"]:.3f} v {m["vmax"]:.2f} {"OK" if m["ok"] else "--"}{"H" if m["held"] > 0.5 else " "}')
    print(f'  rollout {k:2d} goal {int(T["goal_id"][k])}: ' + ' | '.join(outs))
```