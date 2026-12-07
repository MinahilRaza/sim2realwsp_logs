HYPOTHESIS: The target gripper's command integrator runs at about 0.06 per step instead of 0.2 (3.3x slower); the grasp fails when the finger opening is more than about 12 mm above the carton width at lift onset, and the release fails when the 10–16 extra steps of unwinding carry the carton past the compartment; the gripper read-out needs to anticipate both.

The finger replay tool works: with the original weights and each environment's fitted gripper model, the simulated opening reproduces the recorded one up to the firm close within a median of 2.2–2.5 mm (target error at the firm close −0.2 ± 0.9 mm; training is noisier because of the sign dithering, −0.6 ± 4.1 mm). The fitted finger tracking is slower in target, but the release timing rules out a pure force or rate limit, so the slow integrator remains the explanation. Now I can design the read-out edit. I need hidden features that separate four contexts in training: far approach, the last 12 steps before the firm close, the hold during lift and early carry, and the last 13 steps before the open command. I will compute the mean activation of each hidden unit in these contexts and look for units that change state only at the transition I care about: "carry-progress" units (same state in approach and hold, flipped by 13 steps before the open command) and "approach-progress" units (flipped in the last steps before the firm close). If such unit groups exist and give a clean per-step separation across episodes, I can add gripper weight on them with gains set by the required shift.

```python
sel_eps = np.where(ok_tr & (tl_tr > 0))[0]
def ctx_mean(lo_fn, hi_fn):
    acc = []
    for e in sel_eps:
        lo, hi = lo_fn(e), hi_fn(e)
        if hi > lo: acc.append(H1_tr[e, lo:hi])
    return np.concatenate(acc, 0)

ctx = {
    'A0 far approach (10..tc-25)':      ctx_mean(lambda e: 10, lambda e: tc_tr[e] - 25),
    'A1 pre-close (tc-12..tc-1)':       ctx_mean(lambda e: tc_tr[e] - 12, lambda e: tc_tr[e]),
    'G grasping (tc..tc+6)':            ctx_mean(lambda e: tc_tr[e], lambda e: tc_tr[e] + 6),
    'H hold (tc+6..to-25)':             ctx_mean(lambda e: tc_tr[e] + 6, lambda e: to_tr[e] - 25),
    'C0 carry (to-25..to-14)':          ctx_mean(lambda e: to_tr[e] - 25, lambda e: to_tr[e] - 13),
    'C1 pre-release (to-13..to-1)':     ctx_mean(lambda e: to_tr[e] - 13, lambda e: to_tr[e]),
    'R release (to..to+10)':            ctx_mean(lambda e: to_tr[e], lambda e: to_tr[e] + 10),
    'P post (to+10..to+60)':            ctx_mean(lambda e: to_tr[e] + 10, lambda e: to_tr[e] + 60),
    'E end (300..500)':                 ctx_mean(lambda e: 300, lambda e: 500),
}
M = {k: v.mean(0) for k, v in ctx.items()}
keys = list(ctx.keys())
print('samples per context:', {k.split()[0]: len(v) for k, v in ctx.items()})
print('mean a7 pre per context:', {k.split()[0]: round(float(M[k] @ w7 + b7), 2) for k in keys})

mA0, mA1, mG, mH, mC0, mC1, mR, mP, mE = [M[k] for k in keys]
# carry-progress units: approach (A0, A1), grasp and hold states on one side, pre-release on the other
same_side = lambda a, b, m=0.3: (np.sign(a) == np.sign(b)) & (np.abs(a) > m) & (np.abs(b) > m)
cand_rel = np.where(same_side(mA0, mH) & same_side(mA1, mH) & same_side(mG, mH) & (np.sign(mC1) != np.sign(mH)) & (np.abs(mC1 - mH) > 1.0))[0]
print('\ncarry-progress candidates (same state in A0,A1,G,H; flipped in C1):', len(cand_rel))
print(' unit  W2[7,u] |   A0    A1     G     H    C0    C1     R     P     E')
for u in cand_rel[np.argsort(-np.abs(mC1 - mH)[cand_rel])]:
    print(f' {u:4d} {w7[u]:+7.3f} | ' + ' '.join(f'{M[k][u]:+5.2f}' for k in keys))

# approach-progress units: flip between A0 and A1
cand_app = np.where((np.abs(mA1 - mA0) > 0.8))[0]
print('\napproach-progress candidates (|A1 - A0| > 0.8):', len(cand_app))
for u in cand_app[np.argsort(-np.abs(mA1 - mA0)[cand_app])]:
    print(f' {u:4d} {w7[u]:+7.3f} | ' + ' '.join(f'{M[k][u]:+5.2f}' for k in keys))
```