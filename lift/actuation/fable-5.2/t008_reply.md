HYPOTHESIS: The 2-step action delay (plus the softer, about kp 25, controller) makes the policy's lateral and wrist feedback loops ring with a period of about 8 steps during the final descent; the gripper output is sensitive to those joint velocities, so the ringing drags the gripper command across zero several steps early and the fingers close 1 to 2 cm too high on the cube.

The uniform velocity gain scan refutes the simple calibration idea: scaling all joint velocity inputs up makes the trigger earlier, not later (mean offset goes from -0.021 at k=1 to -0.027 at k=1.4 and -0.052 at k=2), so I will not use it. The per-joint swap shows why: the effect is carried mostly by joints 1 and 2 (swapping either alone moves the gripper command from 0.119 to 0.046 or 0.032), and joint 2's velocity at the trigger is about twice the training value, not smaller. That is the slow swing I saw in the matched pair (joint 2 command going from -1 to +1 and back in about 8 steps with the gripper command following), which my chatter measure missed because it is dominated by the step-to-step jitter that is larger in training. An oscillation of amplitude 0.35 on a gripper command that otherwise ramps at 0.04 per step advances the zero crossing by up to 8 steps, about 1.3 cm of descent, which matches the measured early offset. I will now measure the oscillation properly: band-limited amplitude and dominant period of each joint's action and velocity in the descent and hold phases for both environments, the local sensitivity of the gripper command to each joint velocity at the trigger states, and the product sensitivity times velocity difference per joint. If a slow oscillation with period near 8 steps exists in the target only, on specific joints, and it accounts for the gripper shift, the delay-instability explanation is confirmed and the fix should restore phase margin in those loops.

```python
import numpy as np

def band_stats(sig):
    # sig [T]; remove linear trend, return slow-band (period 5..16 steps) rms, fast-band (period 2..4) rms and dominant period
    T = len(sig)
    t = np.arange(T)
    s = sig - np.polyval(np.polyfit(t, sig, 1), t)
    F = np.fft.rfft(s * np.hanning(T)); f = np.fft.rfftfreq(T)
    P = np.abs(F) ** 2
    slow = (f >= 1 / 16) & (f <= 1 / 5); fast = (f > 1 / 4)
    tot = P[1:].sum() + 1e-30
    dom = 1 / f[1:][np.argmax(P[1:])]
    return np.sqrt(P[slow].sum() / T) , np.sqrt(P[fast].sum() / T), dom, P[slow].sum() / tot

def phase_table(o, a, eps, window, what):
    res = []
    for e in eps:
        t0, t1 = window(e)
        if t1 - t0 < 32: continue
        row = []
        for j in range(7):
            sig = a[e, t0:t1, j] if what == 'act' else o[e, t0:t1, 31 + j]
            row.append(band_stats(sig))
        res.append(row)
    return np.array(res)  # [E,7,4]

def win_descent(a):
    def f(e):
        t1 = first_sustained_close(a, e)
        return (t1 - 48, t1) if t1 is not None and t1 > 60 else (0, 0)
    return f
win_hold = lambda e: (372, 500)

for phase, wtr, wtg in [('DESCENT (48 steps before trigger)', win_descent(atr), win_descent(atg)), ('HOLD (372..500)', win_hold, win_hold)]:
    print('\n' + phase)
    for what in ['act', 'vel']:
        R_tr = phase_table(otr, atr, range(20), wtr, what); R_tg = phase_table(otg, atg, range(20), wtg, what)
        print('  %s slow-band rms train :' % what, R_tr[:, :, 0].mean(0).round(4))
        print('  %s slow-band rms target:' % what, R_tg[:, :, 0].mean(0).round(4))
        print('  %s fast-band rms train :' % what, R_tr[:, :, 1].mean(0).round(4))
        print('  %s fast-band rms target:' % what, R_tg[:, :, 1].mean(0).round(4))
        print('  %s median dominant period train :' % what, np.median(R_tr[:, :, 2], 0).round(1))
        print('  %s median dominant period target:' % what, np.median(R_tg[:, :, 2], 0).round(1))

# local sensitivity of a7 to each joint velocity at the target trigger states, and attribution
dv = 0.01
sens = np.zeros((len(rows), 7)); dvel = np.zeros((len(rows), 7))
for i, r in enumerate(rows):
    ot = otg[r['ep'], r['t_tg']].copy(); on = otr[r['ep'], r['t_tr']]
    for j in range(7):
        xp = ot.copy(); xp[31 + j] += dv; xm = ot.copy(); xm[31 + j] -= dv
        sens[i, j] = (preclip(xp[None])[0, 7] - preclip(xm[None])[0, 7]) / (2 * dv)
    dvel[i] = ot[31:38] - on[31:38]
print('\nmean d(a7)/d(v_j) at target trigger states [per rad/s]:', sens.mean(0).round(2))
print('mean velocity difference target - train (rad/s)        :', dvel.mean(0).round(4))
print('mean |velocity difference|                              :', np.abs(dvel).mean(0).round(4))
print('mean attribution sens*dv per joint                      :', (sens * dvel).mean(0).round(3), ' sum %.3f' % (sens * dvel).sum(1).mean())

# time course before trigger in a few target episodes
for e in [4, 0, 3]:
    tt = first_sustained_close(atg, e)
    print('\nTARGET ep %d, 22 steps up to trigger at %d: columns t, a7, a_arm[0,2,4,5,6], v[0,2,4,5,6]' % (e, tt))
    for t in range(tt - 21, tt + 1):
        print('  %3d a7=%+.2f  a=%s  v=%s' % (t, atg[e, t, 7], np.round(atg[e, t, [0, 2, 4, 5, 6]], 2), np.round(otg[e, t, [31, 33, 35, 36, 37]], 3)))
tt = first_sustained_close(atr, 4)
print('\nTRAIN ep 4, 16 steps up to trigger at %d' % tt)
for t in range(tt - 15, tt + 1):
    print('  %3d a7=%+.2f  a=%s  v=%s' % (t, atr[4, t, 7], np.round(atr[4, t, [0, 2, 4, 5, 6]], 2), np.round(otr[4, t, [31, 33, 35, 36, 37]], 3)))
```