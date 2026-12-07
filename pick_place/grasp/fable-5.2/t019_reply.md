HYPOTHESIS: The target gripper's command integrator runs at about 0.06 per step instead of 0.2 (3.3x slower); the gripper read-out starts closing and opening too late for it, and the hidden layer already contains "phase" units that mark approach progress and carry progress, which the read-out can use to anticipate.

The context table shows clean phase units. Eight units (2, 76, 74, 180, 225, 128, 17, 230) hold one state through the far approach, pre-close, grasp and hold, sit near zero 14–25 steps before the open command, and are flipped in the last 13 steps before it; a sign-aligned average of them would be about −0.8 in approach and hold, 0 in mid carry and +0.7 before release. For the approach there are units that switch on only around the carton (34, 20, 179, 219, 51, 216: off in the far approach, on near the firm close and hold, off again late in the carry). What I still need is whether a pre-close drive can be made self-limiting, so the fingers settle near 58–60 mm instead of closing all the way before the hand is down. For that I will measure, with counterfactual passes on approach states, which hidden units respond to finger opening (80 → 60 mm) and how consistently, and also check what the carry-progress units track (carton y, carton height, or hand position) with a descriptive fit, since that determines how reliable they are as a release-timing signal.

```python
# 1) width sensitivity of h1 units in pre-close states (A1) and far approach (A0): set opening to 80 vs 60 mm, finger velocity 0
def states(lo_fn, hi_fn, eps=sel_eps, O=O_tr):
    acc = []
    for e in eps:
        lo, hi = lo_fn(e), hi_fn(e)
        if hi > lo: acc.append(O[e, lo:hi])
    return np.concatenate(acc, 0)
S_A1 = states(lambda e: tc_tr[e] - 12, lambda e: tc_tr[e])
S_A0 = states(lambda e: max(tc_tr[e] - 30, 10), lambda e: tc_tr[e] - 12)

def with_width(S, w, v=0.0):
    o = S.copy(); o[:, 60] = w / 2; o[:, 61] = -w / 2; o[:, 62] = v; o[:, 63] = -v
    return o
for nm, S in [('A1 pre-close states', S_A1), ('A0/A-mid approach states', S_A0)]:
    f80 = policy_forward(W, with_width(S, 0.080)); f60 = policy_forward(W, with_width(S, 0.060)); f45 = policy_forward(W, with_width(S, 0.045))
    dh = f60[4] - f80[4]; dz = f60[5] - f80[5]
    print(f'\n{nm} (n={len(S)}): mean change of pre-clip outputs when opening 80->60 mm:', dz.mean(0).round(2), ' std of a7 change', dz[:, 7].std().round(2))
    print('   80->45 mm:', (f45[5] - f80[5]).mean(0).round(2))
    m = dh.mean(0); sdv = dh.std(0)
    top = np.argsort(-np.abs(m))[:14]
    print('   units most sensitive to opening (mean dh, std dh, W2[7,u], contribution to a7 change):')
    for u in top:
        print(f'     unit {u:3d}: dh {m[u]:+.3f} +- {sdv[u]:.3f}   w7 {w7[u]:+.3f}   contrib {m[u]*w7[u]:+.3f}')
    print('   sum of all contributions to a7 change:', (m * w7).sum().round(3))

# 2) what do the carry-progress units track?  descriptive fit of the sign-aligned average on holding states (to-45 .. to+0)
E_rel = np.array([2, 76, 74, 180, 225, 128, 17, 230])
sig_rel = np.sign(mC1 - mH)[E_rel]
phi_rel_tr = (H1_tr[:, :, E_rel] * sig_rel).mean(-1)
Xs = []; Ys = []
for e in sel_eps:
    for t in range(tc_tr[e] + 6, to_tr[e]):
        o = O_tr[e, t]
        Xs.append([o[7], o[8], o[9], o[49], o[50], o[51], 1.0]); Ys.append(phi_rel_tr[e, t])
Xs = np.array(Xs); Ys = np.array(Ys)
for cols, nm in [([1, 6], 'milk y only'), ([2, 6], 'milk z only'), ([0, 6], 'milk x only'), ([0, 1, 2, 6], 'milk x,y,z'), ([0, 1, 2, 3, 4, 5, 6], 'milk + eef xyz')]:
    c, *_ = np.linalg.lstsq(Xs[:, cols], Ys, rcond=None); r2 = 1 - ((Ys - Xs[:, cols] @ c) ** 2).sum() / ((Ys - Ys.mean()) ** 2).sum()
    print(f'carry-progress feature ~ {nm:16s}: R^2 = {r2:.3f}  coefs {np.round(c, 2)}')
```