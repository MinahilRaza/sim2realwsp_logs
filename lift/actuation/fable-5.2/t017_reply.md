HYPOTHESIS: The 2-step action delay destabilises the arm's lateral and yaw control, carried by the roll and yaw joints 0, 2, 4 and 6 whose position gains (48 to 111 per radian) were tuned for an undelayed arm; their slow limit cycle (8 to 15 steps) feeds through the joint-velocity inputs into the gripper output, which closes too early during descent and opens for several consecutive steps during the hold.

The coupled model narrows the choice. Scaling joint 2 alone is not enough (44 to 84 percent of states remain unstable), joints 2, 4, 6 at 0.55 leave 3 to 14 percent, and joints 0, 2, 4, 6 at 0.55 leave 0, 0, 1 and 4 percent across the four state sets, with the remainder being very slow modes of period about 70 to 80 steps. Adding joint 5 changes little, which fits the per-joint result that the margins of joints 1, 3 and 5 are unchanged or better under the target response; scaling all seven is the cleanest in the model but would also change the saturated descent and the lift on joints 1 and 3, a side effect I cannot verify without a simulator. A factor of 0.7 is insufficient (24 to 29 percent of target hold states unstable) and 0.55 matches the dead-time estimate. At a delay of 3 steps the factor 0.55 leaves 8 to 25 percent mildly unstable, so some extra margin is worth having. I will now compute, per state, the largest gain factor on joints 0, 2, 4, 6 for which no oscillatory mode grows (at delays 2 and 3) to see how much margin 0.55 or 0.5 has, check whether the residual very slow modes already exist in the original training loop (in which case they are benign), and test on smooth training descents whether the slower target descent speed alone shifts the gripper trigger.

```python
import numpy as np

def unstable_osc(nm_states, gvec, P, E, d, max_period=40.0):
    # fraction of states with a growing mode of period < max_period, plus list of worst radius among such modes
    out = []
    for K, pre, G in cache[nm_states]:
        K2 = K.copy()
        for j in range(7):
            K2[j] = 0 if abs(gvec[j] * pre[j]) > 1 else K[j] * gvec[j]
        Kq = K2[:7] @ G; Kv = K2[:7, 31:38]; Kacc = K2[:7, 38:45]
        ca, cv, da, dv = [np.diag(P[:, i]) for i in range(4)]; eu, e1, e2 = [np.diag(E[:, i]) for i in range(3)]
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
        ev = np.linalg.eigvals(A)
        ang = np.abs(np.angle(ev)); per = np.where(ang > 1e-9, 2 * np.pi / np.maximum(ang, 1e-9), np.inf)
        fast = per < max_period
        r_osc = np.abs(ev[fast]).max() if fast.any() else 0.0
        slow = (~fast) & (np.abs(ev - 1) > 1e-6)
        r_slow = np.abs(ev[slow]).max() if slow.any() else 0.0
        out.append((r_osc, r_slow))
    return np.array(out)

gs = np.round(np.arange(1.0, 0.19, -0.05), 2)
def crit_g(nm, joints, P, E, d):
    R = np.array([unstable_osc(nm, gv(joints, g), P, E, d)[:, 0] for g in gs])       # [len(gs), n_states]
    crit = np.zeros(R.shape[1])
    for i in range(R.shape[1]):
        ok = R[:, i] <= 1.001
        # largest g such that it and all smaller tested g are stable
        c = 0.0
        for k in range(len(gs) - 1, -1, -1):
            if ok[k]: c = gs[k]
            else: break
        crit[i] = c
    return crit
print('Largest gain factor on joints 0,2,4,6 with no growing oscillatory mode (period < 40 steps), per state: 5th / 10th / 25th / 50th percentile, and fraction of states stable at g=0.55 and g=0.50')
for d in [2, 3]:
    for nm in cache:
        c = crit_g(nm, [0, 2, 4, 6], P_tg, E_tg, d)
        print('  delay %d %-15s: %.2f / %.2f / %.2f / %.2f   stable at 0.55: %.2f   at 0.50: %.2f   at 0.45: %.2f' % (d, nm, np.percentile(c, 5), np.percentile(c, 10), np.percentile(c, 25), np.percentile(c, 50), (c >= 0.55).mean(), (c >= 0.5).mean(), (c >= 0.45).mean()))

print('\nVery slow modes (period >= 40 steps or non-oscillatory): fraction of states with radius > 1.001 and worst radius')
for label, gvec, P, E, d in [('original policy, training response', np.ones(7), P_tr, E_tr, 0), ('original policy, target response', np.ones(7), P_tg, E_tg, 2),
                             ('joints 0,2,4,6 x0.55, target response', gv([0, 2, 4, 6], 0.55), P_tg, E_tg, 2), ('joints 0,2,4,6 x0.55, training response', gv([0, 2, 4, 6], 0.55), P_tr, E_tr, 0)]:
    print('  %-42s' % label + ' | '.join('%s %.2f / %.3f' % (nm.split('/')[0][:1] + '/' + nm.split('/')[1][:2], (unstable_osc(nm, gvec, P, E, d)[:, 1] > 1.001).mean(), unstable_osc(nm, gvec, P, E, d)[:, 1].max()) for nm in cache))

# effect of the slower descent alone on the trigger: smooth training descents with velocity of the descending joints 1 and 3 scaled to the target speed
def trig_z(o, mod):
    out = []
    for e in range(o.shape[0]):
        x = o[e].copy(); mod(x)
        a7 = policy_act(W, x)[:, 7]; s = a7 > 0; t_tr = None
        for t in range(30, 300):
            if s[t:t + 2].all(): t_tr = t; break
        out.append(o[e, t_tr, 9] if t_tr is not None else np.nan)
    return np.array(out)
def slow13(k):
    def f(x): x[:, 32] *= k; x[:, 34] *= k
    return f
z0 = trig_z(otr, lambda x: None)
for k in [1.0, 0.85, 0.71, 0.6]:
    z = trig_z(otr, slow13(k))
    print('training descents with joints 1,3 velocity x%.2f: trigger offset mean %.4f (shift vs recorded %+.4f m, sd of shift %.4f)' % (k, np.nanmean(z), np.nanmean(z - z0), np.nanstd(z - z0)))
```