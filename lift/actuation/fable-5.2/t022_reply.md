HYPOTHESIS: The 2-step action delay destabilises the arm's lateral and yaw control, carried by the roll and yaw joints 0, 2, 4 and 6 whose position gains (45 to 94 per radian at the median) were tuned for an undelayed arm; their slow limit cycle (8 to 15 steps) feeds through the joint-velocity inputs into the gripper output, which closes too early during descent and, because the fingers respond only to the sign of the command, opens the hand after 5 to 8 consecutive slightly negative commands during the hold.

The scan shows a gradual trade-off with no sharp optimum, so I am keeping 0.5. At the actual delay of 2 steps, 0.5 leaves a growing oscillatory mode in 0.2 percent of all analysed states (worst set 1 percent) against 70 percent for the original, and 0.7 would still leave 7 percent. At a 3-step delay 0.5 leaves 3.6 percent, 0.45 leaves 1.2 and 0.4 leaves 0.5, a modest gain that costs lateral response: the single-joint time constants are 4 to 8.5 steps at 0.5 and 5 to 11 at 0.4, against the 6 steps the fingers take to close, so going lower would make the lateral loops slower than the grasp itself. Since all of this rests on the loop model, I want two last validations before finishing. First, an independent quantitative comparison with the recordings: the per-step growth rate and period of the joint 2 oscillation as it builds up during the target descents, against the model's predicted radius (median 1.05) and period (about 11 steps). Second, sensitivity of the conclusions to the finite-difference step used for the policy gain. If the measured growth is in the predicted range and the result holds across step sizes, I am done.

```python
import numpy as np

# 1) measured growth of the joint-2 oscillation during target descents vs model prediction
growth, periods = [], []
for e in range(20):
    tt = first_sustained_close(atg, e)
    if tt is None or tt < 90: continue
    v = otg[e, 30:tt, 33]                       # joint 2 velocity
    t = np.arange(len(v))
    v = v - np.polyval(np.polyfit(t, v, 2), t)   # remove slow trend
    # local maxima of |v|
    av = np.abs(v)
    pk = [i for i in range(1, len(av) - 1) if av[i] >= av[i - 1] and av[i] > av[i + 1] and av[i] > 1e-4]
    if len(pk) < 5: continue
    pk = np.array(pk)
    c = np.polyfit(pk, np.log(av[pk]), 1)
    growth.append(np.exp(c[0]))
    zc = np.where(np.diff(np.sign(v[len(v) // 2:])) != 0)[0]
    if len(zc) >= 3: periods.append(2 * np.mean(np.diff(zc)))
growth, periods = np.array(growth), np.array(periods)
print('measured per-step amplitude growth of joint-2 velocity oscillation during target descents (n=%d): median %.3f, 25..75%%: %.3f..%.3f' % (len(growth), np.median(growth), np.percentile(growth, 25), np.percentile(growth, 75)))
print('measured period in the second half of the descent: median %.1f steps (25..75%%: %.1f..%.1f)' % (np.median(periods), np.percentile(periods, 25), np.percentile(periods, 75)))
r_orig = np.array([unstable_osc(s, np.ones(7), P_tg, E_tg, 2)[:, 0] for s in ['reach/target', 'descent/target']], dtype=object)
print('model, original policy, target response: radius of the dominant oscillatory mode  reach/target median %.3f  descent/target median %.3f (period about 11)' % (np.median(r_orig[0]), np.median(r_orig[1])))
# same measurement on training descents (should show no slow growth)
gtr = []
for e in range(20):
    tt = first_sustained_close(atr, e)
    if tt is None or tt < 70: continue
    v = otr[e, 20:tt, 33]; t = np.arange(len(v)); v = v - np.polyval(np.polyfit(t, v, 2), t)
    # slow band only (period >= 5) via moving average of 3
    vs = np.convolve(v, np.ones(3) / 3, mode='same'); gtr.append(np.abs(vs[len(vs) // 2:]).mean() / (np.abs(vs[:len(vs) // 2]).mean() + 1e-9))
print('training descents: slow-band joint-2 velocity amplitude, second half / first half of the reach: median %.2f' % np.median(gtr))
gtg = []
for e in range(20):
    tt = first_sustained_close(atg, e)
    if tt is None or tt < 90: continue
    v = otg[e, 20:tt, 33]; t = np.arange(len(v)); v = v - np.polyval(np.polyfit(t, v, 2), t)
    vs = np.convolve(v, np.ones(3) / 3, mode='same'); gtg.append(np.abs(vs[len(vs) // 2:]).mean() / (np.abs(vs[:len(vs) // 2]).mean() + 1e-9))
print('target descents  : slow-band joint-2 velocity amplitude, second half / first half of the reach: median %.2f' % np.median(gtg))

# 2) sensitivity of the model conclusions to the finite-difference step
def frac_with_h(Wd, states, Gfn, P, E, d, hscale):
    rs = []
    for ob in states:
        K = policy_gain(Wd, ob, h=hscale * sig); G = Gfn(ob)
        n = 7 * (4 + d); A = np.zeros((n, n)); s = lambda i: slice(7 * i, 7 * i + 7); I = np.eye(7)
        ca, cv, da, dv = [np.diag(P[:, i]) for i in range(4)]; eu, e1, e2 = [np.diag(E[:, i]) for i in range(3)]
        Kq = K[:7] @ G; Kv = K[:7, 31:38]; Kacc = K[:7, 38:45]
        Arow = np.zeros((7, n)); Arow[:, s(0)] = Kq; Arow[:, s(1)] = Kv + Kacc @ e1; Arow[:, s(2)] = Kacc @ e2; Arow[:, s(3)] = Kacc @ eu
        Urow = np.zeros((7, n)); Urow[:, s(3 + d)] = I
        A[s(0), s(0)] = I; A[s(0), s(1)] = cv; A[s(0)] += ca @ Urow
        A[s(1), s(1)] = dv; A[s(1)] += da @ Urow
        A[s(2), s(1)] = I; A[s(3)] = Urow; A[s(4)] = Arow
        for i in range(1, d): A[s(4 + i), s(3 + i)] = I
        ev = np.linalg.eigvals(A); ang = np.abs(np.angle(ev)); fast = ang > 2 * np.pi / 40
        rs.append(np.abs(ev[fast]).max() if fast.any() else 0.0)
    return (np.array(rs) > 1.001).mean()
Wc = current_weights()
print('\nfinite-difference step (in units of input sd): fraction of states with a growing oscillatory mode under the target response, original -> saved edit')
for hs in [0.005, 0.02, 0.05, 0.1, 0.2]:
    line = []
    for nm, states, Gfn in [('descent/target', D_tg, obs_jac_q), ('hold/target', H_tg, obs_jac_hold), ('hold/train', H_tr, obs_jac_hold)]:
        line.append('%s %.2f -> %.2f' % (nm, frac_with_h(W, states, Gfn, P_tg, E_tg, 2, hs), frac_with_h(Wc, states, Gfn, P_tg, E_tg, 2, hs)))
    print('  h=%.3f : ' % hs + ' | '.join(line))

open('/work/notes.md', 'a').write("""
## Final checks (runs 21-22)
- g scan on joints 0,2,4,6 (pooled over reach/descent/lift/hold states): delay 2: g=1 70% unstable, 0.7 7%, 0.6 1.2%, 0.5 0.2%, 0.45 0%. delay 3: 0.5 3.6%, 0.45 1.2%, 0.4 0.5%. Time constants at 0.5: 4-8.5 steps (finger closing takes 6). Kept 0.5.
- Submitted edit = /work/edited = /work/best_1 (saved in run 20).
""")
print('notes updated; edited tensors:', edited())
```