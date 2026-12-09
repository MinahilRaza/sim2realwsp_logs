HYPOTHESIS: Two causes: (1) the robot's 0.2 s look-ahead sent at 10 Hz turns the policy's fast velocity-feedback dither into real arm motion and a limit cycle around the goal; (2) the arm pathway reads the measured body pitch and roll and holds the fingertip 0.03-0.07 m off the goal until the body reaches the pose the policy commands, which never happens with the body frozen.

The offline closed loop does oscillate and never latches the hold gate, which agrees with the robot, but it is far too violent: fingertip speed averages 1.3-2.0 m/s against 0.2-0.4 m/s recorded, and it also oscillates at goal 0, where the robot was quiet. The wrist roll velocity swing matches (1.0-1.2 rad/s in both), but the elbow and forearm action swings are 5-8 times too large (a2 std about 0.3 against 0.04). So the fitted arm response is too responsive for the heavier joints, which fits the earlier replay result where their velocity error was a large fraction of their signal. The model is not yet a credible test bed. Next I will look at where the replay goes wrong for the elbow and shoulder joints and fit a per-joint tracking lag on top of the cubic move (dead time, natural frequency and damping per joint) against the logged joint positions and velocities, then report the replay error again.

```python
from scipy.optimize import minimize

def replay_joint(g, j, dead, wn, zeta, sub_dt=0.002):
    """Joint follows the planned cubic through a 2nd-order tracking response (wn rad/s, damping zeta). wn=None -> ideal tracking."""
    lt = g['loop_t'] - g['loop_t'][0]; st = g['sent_arm_t'] - g['loop_t'][0]; n = len(lt)
    # planned trajectory segments for this joint (ideal), evaluated on a fine grid
    tf = np.arange(0.0, lt[-1] + sub_dt, sub_dt)
    cmds = [(st[i], g['sent_arm'][i, j]) for i in range(1, n) if st[i] != st[i-1] and np.isfinite(st[i])]
    seg_t0, q0, v0, q1 = 0.0, g['arm_q'][0, j], g['arm_qd'][0, j], g['sent_arm'][0, j]
    qp = np.empty_like(tf); vp = np.empty_like(tf); ci = 0
    for ii, t in enumerate(tf):
        while ci < len(cmds) and cmds[ci][0] + dead <= t:
            ta = cmds[ci][0] + dead
            qa, va = hermite(q0, v0, q1, 0.2, ta - seg_t0)
            seg_t0, q0, v0, q1 = ta, float(qa), float(va), cmds[ci][1]; ci += 1
        qp[ii], vp[ii] = hermite(q0, v0, q1, 0.2, t - seg_t0)
    if wn is None:
        qs, vs = qp, vp
    else:
        qs = np.empty_like(tf); vs = np.empty_like(tf); x, v = g['arm_q'][0, j], g['arm_qd'][0, j]
        for ii in range(len(tf)):
            qs[ii], vs[ii] = x, v
            acc = wn*wn*(qp[ii] - x) + 2*zeta*wn*(vp[ii] - v)
            v = v + acc*sub_dt; x = x + v*sub_dt
    idx = np.clip(np.round(lt/sub_dt).astype(int), 0, len(tf) - 1)
    return qs[idx], vs[idx]

def cost_joint(params, j, ks):
    dead, wn, zeta = params
    if dead < 0 or dead > 0.08 or wn < 10 or wn > 400 or zeta < 0.2 or zeta > 3: return 1e3
    e = 0.0; cnt = 0
    for k in ks:
        g = LG[k]; qs, vs = replay_joint(g, j, dead, wn, zeta)
        e += ((qs - g['arm_q'][:, j])[10:]**2).sum()/0.01**2 + ((vs - g['arm_qd'][:, j])[10:]**2).sum()/0.2**2; cnt += 2*(len(qs) - 10)
    return e/cnt

fit_ks = [1, 2, 3, 8, 9, 14, 19]          # fit on 7 rollouts, validate on the others
ARMFIT = {}
for j in range(6):
    best = None
    for d0 in [0.01, 0.03]:
        for w0 in [40.0, 120.0]:
            r = minimize(cost_joint, x0=[d0, w0, 0.8], args=(j, fit_ks), method='Nelder-Mead', options=dict(maxiter=60, xatol=1e-3, fatol=1e-4))
            if best is None or r.fun < best.fun: best = r
    ARMFIT[j] = best.x
    # validation
    val = [k for k in range(20) if k not in fit_ks]
    eq = []; ev = []; eq0 = []; ev0 = []
    for k in val:
        g = LG[k]; qs, vs = replay_joint(g, j, *best.x); q0_, v0_ = replay_joint(g, j, DEAD[j], None, None)
        eq.append((qs - g['arm_q'][:, j])[10:]); ev.append((vs - g['arm_qd'][:, j])[10:]); eq0.append((q0_ - g['arm_q'][:, j])[10:]); ev0.append((v0_ - g['arm_qd'][:, j])[10:])
    eq, ev, eq0, ev0 = [np.sqrt((np.concatenate(x)**2).mean()) for x in (eq, ev, eq0, ev0)]
    print(f'{jn[j]}: dead {best.x[0]*1e3:5.1f} ms  wn {best.x[1]:6.1f} rad/s  zeta {best.x[2]:.2f} | validation rms q {eq:.4f} (ideal-tracking model {eq0:.4f})  qd {ev:.3f} (ideal {ev0:.3f})')
```