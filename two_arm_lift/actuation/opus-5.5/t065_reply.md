HYPOTHESIS: Robot0's joint damping in the target environment is about half the training value, so robot0 moves too fast and overshoots, disturbing the pot during reach, grasp and hold.

A stronger correction helps a little in the nonlinear model. Raising K from 2 to 2.5 to 3 reduces the target path deviation (2.72, 2.50, 2.42 cm) and the overshoot (8.27, 8.02, 7.77 cm, reference 7.78). But it raises the training-plant cost (1.15, 1.38, 1.60 cm), and the linearised metric moves the other way (0.491 against 0.525 at K=2.5). Per-joint plant matching from my fitted dampings gives K ≈ 2.0-2.15 on joints 0-3 and 5, about 1.5 on joint 4, and an uncertain value on joint 6. So the evidence does not justify departing from K=2. I keep A unchanged unless the next test shows a clear failure-relevant benefit of higher K.

That test starts from the situations the target failures actually went through: recorded target states where robot0 is 5-12 cm from its handle before grasping. From each I roll out 15 steps and compare overshoot past the handle and peak joint speed for the original and A (K=2 and 2.5) on the target plant, against the original on the training plant from the same state. If A brings the overshoot close to the reference in these states, especially in the failure episodes, the fix addresses the pushing mechanism. If even K=2.5 leaves a large gap, braking from these states is limited by clipping.

```python
def near_starts(D, eps, dmin=0.05, dmax=0.12, every=3):
    out = []
    for e in eps:
        o = D['obs'][e]; fg = D['phase_first_step'][e, 2]; fg = 500 if fg < 0 else fg
        d0_ = np.linalg.norm(o[:, 13:16], axis=1)
        ts = [t for t in range(0, min(fg, 150)) if dmin <= d0_[t] < dmax][::every]
        out += [(e, t) for t in ts]
    return out
def brake_stats(Wx, P_r0, starts, D=tg, n=15):
    pen, pk, paths = [], [], []
    for e, t in starts:
        o0 = D['obs'][e, t]; trj = model_rollout_pj(Wx, o0, P_r0, PJt1, n=n)
        h0p = o0[7:10]; u_ = o0[0:3] - h0p; u_[2] = 0; u_ /= np.linalg.norm(u_)
        pen.append(((trj[:, 54:57] - h0p) @ u_).max()); pk.append(np.abs(trj[:, 40:47]).max()); paths.append(trj[:, 54:57])
    return np.array(pen), np.array(pk), np.array(paths)
fail_eps = [e for e in range(20) if not tg['success'][e]]
for grp, eps_ in [('target failures', fail_eps), ('all target', list(range(20)))]:
    st = near_starts(tg, eps_)
    ref = brake_stats(W, PJr0, st)
    print(grp, 'n starts', len(st), '| ref (orig, train plant): overshoot med %.2f p90 %.2f cm, peak|v| med %.3f' % (100*np.median(ref[0]), 100*np.quantile(ref[0], .9), np.median(ref[1])))
    for nm_, Wx_ in [('orig', W), ('A K2', A_), ('A K2.5', build_A(K=2.5))]:
        r_ = brake_stats(Wx_, PJt0, st)
        dist = np.linalg.norm(r_[2] - ref[2], axis=2).mean(1)
        print('   %-7s target plant: overshoot med %.2f p90 %.2f cm | excess over ref med %.2f cm | peak|v| med %.3f | path dist to ref med %.2f cm'
              % (nm_, 100*np.median(r_[0]), 100*np.quantile(r_[0], .9), 100*np.median(r_[0]-ref[0]), np.median(r_[1]), 100*np.median(dist)))
```