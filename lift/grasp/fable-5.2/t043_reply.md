HYPOTHESIS: the cube is heavier in the target environment – the arm moves identically before the grasp, but once the cube is held the arm sags (the policy commands roughly 2.5 times more "up" on joints 1, 3 and 5, yet the gripper still ends lower) and the cube rotates and slips more in the fingers.

The traces show the approach is identical to 0.1 mm until contact, so the arm, controller and gripper are unchanged in free space. After the grasp, the target hold phase has a lower gripper height (63.4 vs 65.3 mm) despite a mean a1 of -0.074 vs -0.029 and a3 of +0.037 vs +0.006. The cube also tilts and slides down in the fingers faster (16.6° vs 5.3° by the end of episode 1). I want to separate "heavier cube" from "slippery cube or weak grip" quantitatively. I will fit a simple per-joint response model (joint displacement per step from action and velocity) on free-space steps, then measure its residual while the cube is held in each environment. A load on the arm should give a consistent residual in the gravity direction during holds, and the target/train ratio estimates the mass ratio. If the residuals are equal in both environments, the difference is friction or grip rather than mass.

```python
from numpy.linalg import lstsq
def feats(O, A):
    # per-step features: action (7), joint vel (7), joint acc (7), const
    return np.concatenate([A[..., :7], O[..., 31:38], O[..., 38:45], np.ones(A.shape[:-1] + (1,))], axis=-1)

def collect(O, A, mask):
    # mask [E, 499] over transitions t -> t+1
    X = feats(O[:, :-1], A[:, :-1])[mask]
    Y = (O[:, 1:, 10:17] - O[:, :-1, 10:17])[mask]
    return X, Y

# free-space: before any closing/contact: t < 70 in both environments (cube untouched: cube z unchanged)
free_tr = np.zeros((100, 499), bool); free_tr[:, 5:70] = True
Xf, Yf = collect(To, Ta, free_tr)
B, *_ = lstsq(Xf, Yf, rcond=None)
res_f = Yf - Xf @ B
print('free-space fit: R2 per joint', (1 - res_f.var(0) / Yf.var(0)).round(4), ' resid sd (mrad)', (res_f.std(0) * 1000).round(3))

def hold_mask(O, S, lo=150):
    m = np.zeros((O.shape[0], 499), bool)
    for i in range(O.shape[0]):
        held = (S[i] > 0) & (opening(O[i]) > 20) & (np.abs(O[i, :, 9]) < 0.03)
        m[i, lo:] = held[lo:-1] & held[lo + 1:]
    return m

mtr = hold_mask(To, Ts); mtg = hold_mask(Go, Gs)
mtr20 = mtr.copy(); mtr20[20:] = False
for nm, O, A, m in (('train hold (all)', To, Ta, mtr), ('train hold (first 20)', To, Ta, mtr20), ('target hold', Go, Ga, mtg)):
    X, Y = collect(O, A, m)
    r = Y - X @ B
    print(f'{nm:22s} n={len(Y):6d} mean residual dq per step (mrad):', (r.mean(0) * 1000).round(3), '| mean action', X[:, :7].mean(0).round(3))

# residual just in pre-grasp free space in target as a check (should be ~0)
free_tg = np.zeros((20, 499), bool); free_tg[:, 5:70] = True
X, Y = collect(Go, Ga, free_tg); print('target free-space residual (mrad):', ((Y - X @ B).mean(0) * 1000).round(4))

# ratio of hold residuals
Xa, Ya = collect(To, Ta, mtr); Xb, Yb = collect(Go, Ga, mtg)
ra = (Ya - Xa @ B).mean(0); rb = (Yb - Xb @ B).mean(0)
print('ratio target/train residual per joint:', (rb / ra).round(2))
print('projection ratio (rb.ra / ra.ra):', round(float(rb @ ra / (ra @ ra)), 2))
```