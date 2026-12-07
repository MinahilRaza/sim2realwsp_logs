HYPOTHESIS: The target environment delays every action by 2 control steps and uses a weaker joint tracking gain (kp about 30 instead of 50); the handle turn then advances at a third of the training speed while joint 1 runs at near free speed, so on rotated doors joint 1 reaches about 0.8 rad (where the policy stops pushing) before the handle reaches the 1.2 rad that releases the latch.

The decomposition is clear. Joint 1 carries the turn (+0.017 m/s along the arc, with almost no load, 0.06 action units). Joint 2 is back-driven (-0.008 m/s; load 1.26 against a saturated command of 0.985). Joint 5 moves freely against the arc (-0.004 m/s). The net is 0.0081 m/s in the last stretch, against 0.0243 m/s in training. Joint 2 is back-driven in training too, so this is the learned strategy running at reduced force, not a new failure mode. The fixed-load model predicts the saved edit raises arc speed by 1.24 times early and 1.57 times late.

That model keeps each joint's load fixed when commands change, which could mislead, because the loads are mostly constraint forces that redistribute. I will cross-check with a constrained-motion model: the gripper point can only move along the handle arc, so joint velocities are the commands projected onto the motions that keep the two normal directions fixed. First I check from data that the gripper really moves only along the arc. Then I compare this model's predicted joint velocities and arc speed with the recorded ones. If it reproduces them, I will use it to re-predict the edit's gain; if the two models agree, my confidence in the saved edit rises, and if they disagree I need to revisit which rows to scale.

```python
def turn_frame(D, e, lo=0.3, hi=1.1):
    """unit tangent of the handle-point path during the turn, and two unit normals"""
    o = D['obs'][e]
    m = (o[:, 13] > lo) & (o[:, 13] < hi) & (o[:, 6] < 0.08)
    X = np.c_[o[m, 13], np.ones(m.sum())]
    c, *_ = np.linalg.lstsq(X, o[m, 3:6], rcond=None)          # handle point vs handle angle (hinge coupling included)
    t_ = c[0] / np.linalg.norm(c[0])
    n1 = np.cross(t_, [0, 0, 1.0]); n1 /= np.linalg.norm(n1)
    n2 = np.cross(t_, n1)
    return t_, n1, n2, np.linalg.norm(c[0])

def constrained_check(D, e, PL, delay, lo=0.3, hi=1.1, tmax=280):
    o = D['obs'][e]; v = o[:, 35:42]; a = np.clip(D['actions'][e, :, :7], -1, 1)
    t_, n1, n2, rad = turn_frame(D, e, lo, hi)
    kk = PL['B'] / (1 - PL['A'])
    out = dict(vt=[], vn1=[], vn2=[], v=[], vfree=[], vproj=[], s_obs=[], s_proj=[], rP=[], r=[], u=[])
    for t in range(delay + 3, 497):
        if lo < o[t, 13] < hi and o[t, 6] < 0.1 and t < tmax:
            J = geo_jac(o[t, 14:21])
            ev = J @ v[t]
            r = t_ @ J; N = np.vstack([n1 @ J, n2 @ J])
            P = np.eye(7) - N.T @ np.linalg.solve(N @ N.T, N)
            u = a[t - delay - 3:t - delay + 1].mean(0)          # commands acting over the last few steps (steady-state view)
            out['vt'].append(t_ @ ev); out['vn1'].append(n1 @ ev); out['vn2'].append(n2 @ ev)
            out['v'].append(v[t - 2:t + 2].mean(0)); out['vfree'].append(kk * u); out['vproj'].append(kk * P @ u)
            out['s_obs'].append(r @ v[t - 2:t + 2].mean(0)); out['s_proj'].append(kk * r @ P @ u)
            out['rP'].append(P @ r); out['r'].append(r); out['u'].append(u)
    return {k_: np.array(v_) for k_, v_ in out.items()}

for nm_, D_, PL_, dl_, eps_ in (("TARGET failures", tg, PL_TG, 2, fail_specific),
                              ("TARGET successes", tg, PL_TG, 2, [i for i in range(20) if suc_t[i]]),
                              ("TRAIN (matched to failures)", tr, PL_TR, 0, fail_specific)):
    R_ = [constrained_check(D_, e, PL_, dl_) for e in eps_]
    cat = lambda k_: np.concatenate([x[k_] for x in R_])
    vt, vn1, vn2 = cat('vt'), cat('vn1'), cat('vn2')
    v_, vf, vp = cat('v'), cat('vfree'), cat('vproj')
    print(f"\n=== {nm_}: n={len(vt)}")
    print(f"  gripper speed: tangent mean {vt.mean():+.4f} m/s, rms normal-1 {np.sqrt((vn1**2).mean()):.4f}, rms normal-2 {np.sqrt((vn2**2).mean()):.4f} (mean {vn1.mean():+.4f}, {vn2.mean():+.4f})")
    print("  mean joint velocity recorded :", np.round(v_.mean(0), 3))
    print("  mean free-arm prediction k*u :", np.round(vf.mean(0), 3))
    print("  mean constrained prediction  :", np.round(vp.mean(0), 3))
    cc = [np.corrcoef(v_[:, j], vp[:, j])[0, 1] for j in range(7)]
    cf = [np.corrcoef(v_[:, j], vf[:, j])[0, 1] for j in range(7)]
    print("  per-joint corr recorded vs constrained:", np.round(cc, 2), " vs free:", np.round(cf, 2))
    so, sp = cat('s_obs'), cat('s_proj')
    print(f"  arc speed: recorded mean {so.mean():.4f}, constrained model (no handle resistance) mean {sp.mean():.4f}, corr {np.corrcoef(so, sp)[0,1]:.2f}")
    print("  mean tangent row r            :", np.round(cat('r').mean(0), 3))
    print("  mean projected tangent row rP :", np.round(cat('rP').mean(0), 3))
    print("  mean command u                :", np.round(cat('u').mean(0), 3))
```