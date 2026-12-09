HYPOTHESIS: Two causes: (1) the policy's fast frame-to-frame velocity feedback has a loop gain well above 1 once the robot's 0.2 s look-ahead at 10 Hz passes fast action changes to the arm, producing the limit cycle; (2) the arm pathway reads the measured body pitch and roll and holds the fingertip 0.03-0.07 m off the goal until the body reaches the commanded pose, which never happens with the body frozen.

The per-frame gains confirm that the policy differences velocity across frames. For the wrist roll target reading wrist roll velocity the six frame gains are -0.09, +0.05, +0.09, +0.13, -0.07, -0.24, which sum to -0.12 while their absolute values sum to 0.66; averaged over all target and velocity pairs the ratio is 2.85. So the response to a velocity change between frames is several times larger than the response to a steady velocity, and the robot's command, refreshed only every fifth step, produces exactly such changes. The margin scan shows frame-averaging tolerates up to about 1.5 times the original strength before oscillation appears (1-3 of 100 at 1.5, 17 at 2), while plain scaling is quiet up to 0.2 and fails at 0.25. So averaging at half strength has a margin of about 3 and keeps half of the slow velocity feedback, against a margin of about 2 and 10% for scaling to 0.1. Next I will check what the retained velocity feedback buys: settling time and how far the joint path during the reach departs from the original policy's path, for four final candidates combined with the body routing, in both models. I will also run a sign control on the routing (negative strength should make the hold error worse).

```python
def settle_time(r, dt=None):
    """First time after which dist stays < 0.05 and speed < 0.2 until the end (s); nan if never."""
    ok = (r['dist'] < 0.05) & (r['speed'] < 0.20); n = ok.shape[0]
    t = r['t'] if 't' in r else np.arange(n)*0.02
    out = np.full(ok.shape[1], np.nan)
    for i in range(ok.shape[1]):
        bad = np.where(~ok[:, i])[0]
        if len(bad) == 0: out[i] = 0.0
        elif bad[-1] < n - 1: out[i] = t[bad[-1] + 1]
    return out

FINAL = [('F0 scale 0 + route', edit_combo(Wn, 0.0, 0.8)), ('F1 scale 0.1 + route', edit_combo(Wn, 0.1, 0.8)),
         ('F2 average x0.5 + route', edit_body_route(edit_vel_average(Wn, 0.5), 0.8, 0.8)), ('F3 average x0.25 + route', edit_body_route(edit_vel_average(Wn, 0.25), 0.8, 0.8)),
         ('F4 average x1 + route', edit_body_route(edit_vel_average(Wn, 1.0), 0.8, 0.8))]
t0 = time.time()
ref_tr = sim_train_batch2(Wn, TGT_tr, Q0_tr, AH0_tr, F1_tr, noise=False); st_ref = settle_time(ref_tr)
print(f'training-side model, ORIGINAL (no noise): success {ref_tr["ok"].sum()}, settle time median {np.nanmedian(st_ref):.2f} s, p90 {np.nanpercentile(st_ref, 90):.2f} s')
print(f'{"candidate":26s} | training-side: succ, settle p50/p90 (s), max tip-path deviation from original during first 3 s p50/p90/max (m) | robot-side: succ ideal/play, settle p50/p90 (s)')
for name, Wv in FINAL:
    a = sim_train_batch2(Wv, TGT_tr, Q0_tr, AH0_tr, F1_tr, noise=False); sa = settle_time(a)
    # tip path deviation: need tip positions; recompute from dist is not enough -> rerun short with joint logging
    b = sim_target_batch(Wv, TGT_tr, Q0_tr, AH0_tr); sb = settle_time(b); c = sim_target_batch(Wv, TGT_tr, Q0_tr, AH0_tr, play=(0, 0.012, 0, 0, 0, 0))
    dev = np.abs(a['dist'][:150] - ref_tr['dist'][:150]).max(0)       # difference in distance-to-goal profile during the reach
    print(f'{name:26s} | {a["ok"].sum():3d}  {np.nanmedian(sa):.2f}/{np.nanpercentile(sa, 90):.2f}  dist-profile dev {np.median(dev):.3f}/{np.percentile(dev, 90):.3f}/{dev.max():.3f} | {b["ok"].sum():3d}/{c["ok"].sum():3d}  {np.nanmedian(sb):.2f}/{np.nanpercentile(sb, 90):.2f}')
print('time %.0f s' % (time.time() - t0))

# sign control for the routing (static hold error over the 99 goals)
for kp in [-0.8, 0.0, 0.8]:
    Q, A, E, res = fixed_point_batch(edit_body_route(Wn, kp, kp), TGT, Q0, A0, F1); d = np.linalg.norm(E, axis=1)
    print(f'routing strength {kp:+.1f}: static hold error p50 {np.median(d):.3f} p90 {np.percentile(d, 90):.3f}  <0.05: {(d < 0.05).sum()}')
```