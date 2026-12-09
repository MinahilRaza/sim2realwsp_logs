HYPOTHESIS: Two causes: (1) the robot's 0.2 s look-ahead sent at 10 Hz turns the policy's fast velocity-feedback dither into real arm motion and a limit cycle around the goal; (2) the arm pathway reads the measured body pitch and roll and holds the fingertip 0.03-0.07 m off the goal until the body reaches the pose the policy commands, which never happens with the body frozen.

The setup is restored and the compact logs are cached, so no new evidence came from the last run. Now I will do the arm response fit that timed out, in vectorised form. For each joint I evaluate the planned cubic trajectory per command segment on a 1 ms grid, pass it through a second-order tracking response applied as a discrete filter, and compare with the measured positions and velocities over a small grid of dead time, natural frequency and damping. I fit on 7 rollouts and report the error on the other 13. If the heavier joints prefer a clear tracking lag and their velocity error drops well below the ideal-tracking value, that explains why the first closed loop was too violent and gives a better arm response for testing edits.

```python
from scipy.signal import lfilter, bilinear
import time
FDT = 0.001
def planned(g, j, dead):
    lt0 = g['loop_t'][0]; st = g['sent_arm_t'] - lt0; n = len(st)
    ci = np.where((np.diff(st) != 0) & np.isfinite(st[1:]))[0] + 1
    ta = st[ci] + dead; tg = g['sent_arm'][ci, j]
    tf = np.arange(0.0, g['loop_t'][-1] - lt0 + FDT, FDT)
    qp = np.empty_like(tf); vp = np.empty_like(tf)
    s_t0, q0, v0, q1 = 0.0, g['arm_q'][0, j], g['arm_qd'][0, j], g['sent_arm'][0, j]
    bounds = np.r_[ta, np.inf]; start = 0.0
    for s in range(len(ta) + 1):
        end = bounds[s]
        i0, i1 = np.searchsorted(tf, start), np.searchsorted(tf, end)
        if i1 > i0: qp[i0:i1], vp[i0:i1] = hermite(q0, v0, q1, 0.2, tf[i0:i1] - s_t0)
        if s < len(ta):
            qa, va = hermite(q0, v0, q1, 0.2, end - s_t0)
            s_t0, q0, v0, q1 = end, float(qa), float(va), tg[s]; start = end
    return tf, qp, vp
def track(tf, qp, wn, zeta):
    if wn is None: return qp, np.gradient(qp, FDT)
    bz, az = bilinear([2*zeta*wn, wn*wn], [1.0, 2*zeta*wn, wn*wn], fs=1.0/FDT)
    qs = lfilter(bz, az, qp - qp[0]) + qp[0]
    return qs, np.gradient(qs, FDT)
def sample(g, tf, x):
    return x[np.clip(np.round((g['loop_t'] - g['loop_t'][0])/FDT).astype(int), 0, len(tf) - 1)]

fit_ks = [1, 2, 3, 8, 9, 14, 19]; val_ks = [k for k in range(20) if k not in fit_ks]
def score(j, dead, wn, zeta, ks):
    eq = []; ev = []
    for k in ks:
        g = LG[k]; tf, qp, vp = planned(g, j, dead); qs, vs = track(tf, qp, wn, zeta)
        eq.append((sample(g, tf, qs) - g['arm_q'][:, j])[10:]); ev.append((sample(g, tf, vs) - g['arm_qd'][:, j])[10:])
    eq = np.concatenate(eq); ev = np.concatenate(ev)
    return np.sqrt((eq**2).mean()), np.sqrt((ev**2).mean())

t0 = time.time(); ARMFIT = {}
for j in range(6):
    best = None
    for dead in [0.0, 0.01, 0.02, 0.03, 0.04]:
        for wn in [20.0, 30.0, 45.0, 70.0, 110.0, None]:
            for zeta in ([0.7, 1.0, 1.5] if wn is not None else [1.0]):
                eq, ev = score(j, dead, wn, zeta, fit_ks); c = (eq/0.01)**2 + (ev/0.2)**2
                if best is None or c < best[0]: best = (c, dead, wn, zeta)
    ARMFIT[j] = best[1:]
    eqv, evv = score(j, *best[1:], val_ks); eq0, ev0 = score(j, [0.04, 0.03, 0.04, 0.03, 0.02, 0.02][j], None, 1.0, val_ks)
    sig = np.sqrt(np.mean(np.concatenate([LG[k]['arm_qd'][10:, j] for k in val_ks])**2))
    print(f'{jn[j]}: dead {best[1]*1e3:4.0f} ms  wn {best[2]}  zeta {best[3]} | validation rms q {eqv:.4f} rad (ideal tracking {eq0:.4f})  qd {evv:.3f} rad/s (ideal {ev0:.3f}; signal rms {sig:.3f})')
print('time %.1f s' % (time.time() - t0))
np.save('/work/armfit.npy', np.array([[a, (b if b is not None else np.nan), c] for a, b, c in ARMFIT.values()]))
```