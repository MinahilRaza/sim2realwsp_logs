HYPOTHESIS: Two causes: (1) the robot's 0.2 s look-ahead sent at 10 Hz turns the policy's fast velocity-feedback dither into real arm motion and a limit cycle around the goal; (2) the arm pathway reads the measured body pitch and roll and holds the fingertip 0.03-0.07 m off the goal until the body reaches the pose the policy commands, which never happens with the body frozen.

The windowed comparison shows where the offline loop departs from the robot: from the first second its shoulder pitch oscillates strongly (action std 0.18-0.29 and velocity std 1.4 rad/s, against 0.02-0.03 and 0.1-0.2 rad/s recorded), and it never settles at goal 0, where the robot becomes completely still after about 2 s (action std 0.002). So the model has a small-signal instability in the proximal joints that the real arm does not have. The likely reason is that the real shoulder and elbow do not follow small, fast command changes the way the cubic model assumes. Next I will test that directly on the logs: for each joint, regress the measured velocity on the velocity the model predicts from the sent commands, separately for the reach phase and the hold phase. A slope near 1 in the reach but well below 1 in the hold phase for the proximal joints would confirm that their response to small fast commands is attenuated, and tell me by how much.

```python
def planned_all(g, dead):
    """Ideal cubic model for all 6 joints, sampled at loop times: returns q, v [n, 6]."""
    lt0 = g['loop_t'][0]; st = g['sent_arm_t'] - lt0; lt = g['loop_t'] - lt0; n = len(st)
    ci = np.where((np.diff(st) != 0) & np.isfinite(st[1:]))[0] + 1
    Q = np.zeros((n, 6)); V = np.zeros((n, 6))
    for j in range(6):
        ta = st[ci] + dead[j]; tg = g['sent_arm'][ci, j]
        s_t0, q0, v0, q1 = 0.0, g['arm_q'][0, j], g['arm_qd'][0, j], g['sent_arm'][0, j]
        bounds = np.r_[ta, np.inf]; start = 0.0
        for s in range(len(ta) + 1):
            end = bounds[s]; i0, i1 = np.searchsorted(lt, start), np.searchsorted(lt, end)
            if i1 > i0: Q[i0:i1, j], V[i0:i1, j] = hermite(q0, v0, q1, 0.2, lt[i0:i1] - s_t0)
            if s < len(ta):
                qa, va = hermite(q0, v0, q1, 0.2, end - s_t0); s_t0, q0, v0, q1 = end, float(qa), float(va), tg[s]; start = end
    return Q, V

def band(x, lo_steps=None):
    """Remove slow trend: subtract a centred moving average of 15 steps (keeps content faster than ~0.3 s)."""
    kern = np.ones(15)/15.0
    return x - np.apply_along_axis(lambda c: np.convolve(c, kern, mode='same'), 0, x)

res = {ph: dict(num=np.zeros(6), den=np.zeros(6), mm=np.zeros(6), n=0) for ph in ['reach (steps 5-45)', 'hold g1-3 (steps 120+)', 'hold g0 quiet']}
for k in range(20):
    g = LG[k]; Qm, Vm = planned_all(g, DEAD); vmeas = g['arm_qd'][:, :6]; n = len(Vm)
    gid = int(T['goal_id'][k])
    segs = [('reach (steps 5-45)', slice(5, 45), False)]
    if gid != 0 and n > 150: segs.append(('hold g1-3 (steps 120+)', slice(120, n - 8), True))
    for ph, slc, hp in segs:
        a = band(Vm)[slc] if hp else Vm[slc]; b = band(vmeas)[slc] if hp else vmeas[slc]
        res[ph]['num'] += (a*b).sum(0); res[ph]['den'] += (a*a).sum(0); res[ph]['mm'] += (b*b).sum(0); res[ph]['n'] += len(a)
print('Measured joint velocity regressed on the velocity predicted from the sent commands (ideal cubic model)')
for ph, r in res.items():
    if r['n'] == 0: continue
    slope = r['num']/r['den']; corr = r['num']/np.sqrt(r['den']*r['mm'])
    print(f'{ph:24s} slope {slope.round(2)}  corr {corr.round(2)}  rms model {np.sqrt(r["den"]/r["n"]).round(3)}  rms measured {np.sqrt(r["mm"]/r["n"]).round(3)}')

# amplitude of fast swings of the SENT command per joint in the hold phase (difference between successive sends), goals 1-3
ds = []
for k in range(20):
    if int(T['goal_id'][k]) == 0: continue
    g = LG[k]; st = g['sent_arm_t']; ci = np.where(np.diff(st) != 0)[0] + 1; ci = ci[ci > 120]
    ds.append(np.abs(np.diff(g['sent_arm'][ci], axis=0)))
ds = np.concatenate(ds)
print('hold phase, goals 1-3: |change of sent command between successive sends| median', np.median(ds, 0).round(3), ' 90th pct', np.percentile(ds, 90, 0).round(3))
```