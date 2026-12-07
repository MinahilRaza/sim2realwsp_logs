HYPOTHESIS: The 2-step action delay pushes the policy's position feedback on the lateral and wrist joints (0, 2, 4, 5, 6) past its stability limit, because those loops were tuned at gains of 34 to 111 per radian for an undelayed arm; the resulting oscillation (period about 11 steps) modulates the gripper command so the fingers close 1 to 2 cm too high, and in the hold phase it probably also produces multi-step gripper-open commands that loosen the grip.

The pathway test localises the instability to the position pathway. Halving the position gains in the model drops the unstable fraction from 0.91 to 0.37 at target states and from 0.84 to 0.12 at training states, and removing them leaves 0.16 and 0.02; halving velocity gain helps only partly (0.78 and 0.47), removing it does not help, and doubling either position or velocity gain makes every state unstable. That also explains why the lead failed: it doubles the effective velocity gain, which the delayed loop cannot take. The own-joint gains are large on exactly the oscillating joints (position -63, -111, -48, -34, -68 per rad; velocity -3 to -12 per rad/s), while joints 1 and 3 are saturated during descent and contribute no feedback there. So the loop gain as a whole is too high for a delayed arm, and the candidate that fits is a lower action gain on those joints: all feedback terms scale together, which the earlier run showed stabilises all sampled descent states at 0.5 and nearly all at 0.7. Before choosing the amount and the joint set I need the same analysis for the lift and hold phase, where the cube moves with the gripper and joints 1 and 3 are no longer saturated, and I want to check the suspected hold-phase mechanism directly by counting runs of consecutive gripper-open commands and the grip width variation in both environments.

```python
import numpy as np

# --- hold-phase gripper behaviour: runs of consecutive open commands, finger gap variation, cube slip ---
def run_lengths(x):
    runs, c = [], 0
    for v in x:
        if v: c += 1
        elif c: runs.append(c); c = 0
    if c: runs.append(c)
    return runs
def hold_grip_stats(o, a, d, eps):
    out = []
    for e in eps:
        lifted = np.where(d['is_success'][e] > 0)[0]
        if len(lifted) < 150: continue
        t0 = lifted[0] + 20; t1 = lifted[-1] if not d['success'][e] else 500
        seg = slice(t0, t1)
        r = run_lengths(a[e, seg, 7] < 0)
        gap = o[e, seg, 56] - o[e, seg, 57]
        slip = np.linalg.norm(o[e, t1 - 1, 7:10]) - np.linalg.norm(o[e, t0, 7:10])
        out.append([e, (a[e, seg, 7] < 0).mean(), max(r) if r else 0, np.mean(r) if r else 0, gap.std(), gap.max() - gap.min(), slip, a[e, seg, 7].mean()])
    return np.array(out)
Hs_tr = hold_grip_stats(otr, atr, tr, range(100)); Hs_tg = hold_grip_stats(otg, atg, tg, range(20))
cols = ['ep', 'frac a7<0', 'longest open run', 'mean open run', 'gap sd', 'gap range', 'slip (m)', 'mean a7']
print('HOLD gripper stats (means)   :', cols[1:])
print('  train (n=%d):' % len(Hs_tr), Hs_tr[:, 1:].mean(0).round(4))
print('  target(n=%d):' % len(Hs_tg), Hs_tg[:, 1:].mean(0).round(4))
print('  target per episode:'); print(np.round(Hs_tg, 4))

# --- linear loop analysis at hold states (cube moves with the gripper) ---
def collect_hold(o, a, d, eps, Wd=W, times=(300, 340, 380, 420, 460)):
    out = []
    for e in eps:
        for t in times:
            if d['is_success'][e, t] > 0 and (o[e, t, 56] - o[e, t, 57]) > 0.03:
                out.append(o[e, t])
    return out
H_tr = collect_hold(otr, atr, tr, range(20)); H_tg = collect_hold(otg, atg, tg, range(20))
print('\nhold states: train %d, target %d' % (len(H_tr), len(H_tg)))

def obs_jac_hold(obs):
    G = obs_jac_q(obs, grasped=True); G[7:10] = 0
    return G
def closed_loop_G(K, G, P, E, d):
    Kq = K[:7] @ G; Kv = K[:7, 31:38]; Kacc = K[:7, 38:45]
    ca, cv, da, dv = [np.diag(P[:, i]) for i in range(4)]
    eu, e1, e2 = [np.diag(E[:, i]) for i in range(3)]
    I = np.eye(7); n = 7 * (4 + d); A = np.zeros((n, n)); s = lambda i: slice(7 * i, 7 * i + 7)
    Arow = np.zeros((7, n)); Arow[:, s(0)] = Kq; Arow[:, s(1)] = Kv + Kacc @ e1; Arow[:, s(2)] = Kacc @ e2; Arow[:, s(3)] = Kacc @ eu
    if d == 0: Urow = Arow
    else: Urow = np.zeros((7, n)); Urow[:, s(3 + d)] = I
    A[s(0), s(0)] = I; A[s(0), s(1)] = cv; A[s(0)] += ca @ Urow
    A[s(1), s(1)] = dv; A[s(1)] += da @ Urow
    A[s(2), s(1)] = I; A[s(3)] = Urow
    if d >= 1:
        A[s(4)] = Arow
        for i in range(1, d): A[s(4 + i), s(3 + i)] = I
    ev = np.linalg.eigvals(A); k = np.argmax(np.abs(ev)); ang = abs(np.angle(ev[k]))
    return abs(ev[k]), (2 * np.pi / ang if ang > 1e-6 else np.inf)
def summ_states(Wd, states, P, E, d, Gfn):
    res = np.array([closed_loop_G(policy_gain(Wd, ob), Gfn(ob), P, E, d) for ob in states])
    un = res[:, 0] > 1.001
    return np.median(res[:, 0]), np.percentile(res[:, 0], 90), un.mean(), (np.median(res[un, 1]) if un.any() else np.nan)
fmt = lambda r: '%.3f %.3f %.2f %5.1f' % r
print('\nHOLD states, original policy. Columns: median radius, 90th pct, fraction unstable, period of unstable mode')
print('  train states / train plant  :', fmt(summ_states(W, H_tr, P_tr, E_tr, 0, obs_jac_hold)))
print('  train states / target plant :', fmt(summ_states(W, H_tr, P_tg, E_tg, 2, obs_jac_hold)))
print('  target states / target plant:', fmt(summ_states(W, H_tg, P_tg, E_tg, 2, obs_jac_hold)))
print('  train states / kp25 delay 0 :', fmt(summ_states(W, H_tr, P_tg, E_tg, 0, obs_jac_hold)))
print('  train states / kp50 delay 2 :', fmt(summ_states(W, H_tr, P_tr, E_tr, 2, obs_jac_hold)))

print('\nCandidate B (output gain g) at HOLD states, target plant.  [lateral = joints 0,2,4,5,6 ; all = joints 0..6]')
for joints, nm in [([0, 2, 4, 5, 6], 'lateral'), (list(range(7)), 'all arm')]:
    for g in [0.8, 0.7, 0.6, 0.5, 0.4]:
        Wd = scale_outputs(W, g, joints)
        print('  %-8s g=%.1f | train hold states: %s | target hold states: %s | descent(target states): %s' % (
            nm, g, fmt(summ_states(Wd, H_tr, P_tg, E_tg, 2, obs_jac_hold)), fmt(summ_states(Wd, H_tg, P_tg, E_tg, 2, obs_jac_hold)),
            fmt(summ_states(Wd, [ob for ob, K in S_tg], P_tg, E_tg, 2, obs_jac_q))))
```