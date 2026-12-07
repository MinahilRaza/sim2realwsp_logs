HYPOTHESIS: the cube is about three times heavier in the target environment; it is clamped off-centre between asymmetric fingers (a configuration absent from training), and the policy's extrapolated responses to both the off-centre cube reading and the asymmetric finger readings press the hand down instead of lifting (stall and jams); the weight also loads the arm in every hold, and tipped cubes freeze the policy on an out-of-range tilt reading.

The new builder is wrong in its constant term. The invariance check passes (shifting cube and fingers together changes actions by 1e-7), so the two finger columns are right. But the policy no longer matches the observation-level counterfactual, nor the saved edit on states with symmetric fingers (differences up to 1.6), and it disturbs the approach. That can only be the bias: I mangled the constant when converting between raw and normalised finger positions. Nothing was saved, so the stored edit is still the verified G1+E1+F2.

Redoing the algebra, replacing each finger position by plus or minus the half-opening gives columns k·sd56 and -k·sd57 with k = 0.5·(w56/sd56 - w57/sd57), and a single bias term k·(mu56 - mu57) - w56·mu56/sd56 - w57·mu57/sd57. I will rebuild with that and repeat the same three identity checks (equals the saved edit when the option is off, equals the observation-level counterfactual, equals the saved edit on symmetric fingers) before looking at any behaviour numbers.

```python
def build2(Wb, alpha=0.5, tilt_scale=0.0, m=1.0, unit=125, sym=1.0):
    Wn = {k: v.copy() for k, v in Wb.items()}
    W0o = Wb['W0']; b0 = Wb['b0'].copy()
    # E1: tilt reading (cube_quat x, y) scaled around the upright value 0
    for k in (3, 4):
        Wn['W0'][:, k] = tilt_scale * W0o[:, k]
        b0 = b0 + (1 - tilt_scale) * W0o[:, k] * (0.0 - mu[k]) / sd[k]
    w56, w57, w8 = W0o[:, 56], W0o[:, 57], W0o[:, 8]
    # S1: finger columns read only the half-opening h = (q1 - q2)/2, i.e. q1 -> h, q2 -> -h
    kk = 0.5 * (w56 / sd[56] - w57 / sd[57])
    c56_sym = kk * sd[56]; c57_sym = -kk * sd[57]
    const_sym = kk * (mu[56] - mu[57]) - w56 * mu[56] / sd[56] - w57 * mu[57] / sd[57]
    c56 = (1 - sym) * w56 + sym * c56_sym; c57 = (1 - sym) * w57 + sym * c57_sym
    b0 = b0 + sym * const_sym
    # G1: cube y offset read relative to the finger midpoint: g2c_y + alpha*(q1 + q2)
    Wn['W0'][:, 56] = c56 + alpha * w8 * sd[56] / sd[8]
    Wn['W0'][:, 57] = c57 + alpha * w8 * sd[57] / sd[8]
    b0 = b0 + alpha * w8 * (mu[56] + mu[57]) / sd[8]
    Wn['b0'] = b0
    # F2: load feed-forward through unit 125
    for i, c in C_LOAD.items():
        Wn['W2'][i, unit] = Wb['W2'][i, unit] + m * c / 2; Wn['b2'][i] = Wb['b2'][i] + m * c / 2
    return Wn

W2c = build2(W)
print('check 1: build2(sym=0) == saved:', all(np.allclose(build2(W, sym=0.0)[k], Wsaved[k]) for k in ('W0', 'b0', 'W2', 'b2')))
print('check 2: max |build2(obs) - (E1+F2)(symmetrised obs)| =', np.abs(policy_act(W2c, Otest) - policy_act(WE1F2, symmetrise(Otest))).max())
print('check 3: max |build2 - saved| on states with exactly symmetric fingers =', np.abs(policy_act(W2c, Osym) - policy_act(Wsaved, Osym)).max())
for dsh in (0.010, -0.010):
    O2 = Otest.copy(); O2[:, 56] += dsh; O2[:, 57] += dsh; O2[:, 8] -= dsh
    print(f'check 4: shift cube+fingers by {dsh*1000:+.0f} mm: max |action change| new {np.abs(policy_act(W2c, O2) - policy_act(W2c, Otest)).max():.2e} | saved {np.abs(policy_act(Wsaved, O2) - policy_act(Wsaved, Otest)).max():.3f} | original {np.abs(policy_act(W, O2) - policy_act(W, Otest)).max():.3f}')

print('\nvertical drive: original -> saved (G1+E1+F2) -> new (G1+S1+E1+F2); mean |d arm a| new vs original, new vs saved; a7>0 original -> new')
for gn, O in classes.items():
    v0, a0_ = drive_and_grip(W, O); v1, a1_ = drive_and_grip(Wsaved, O); v2, a2_ = drive_and_grip(W2c, O)
    print(f'  {gn:28s}: {v0.mean():+.3f} -> {v1.mean():+.3f} -> {v2.mean():+.3f} | {np.abs(a2_[:,:7]-a0_[:,:7]).mean():.4f}, {np.abs(a2_[:,:7]-a1_[:,:7]).mean():.4f} | a7>0 {np.mean(a0_[:,7]>0):.2f} -> {np.mean(a2_[:,7]>0):.2f}')
cs2 = curve(W2c, st)
print('stall settles at: new %.1f mm (heavy cube), %.1f mm (light cube); saved %.1f mm' % ((st[:, 2].mean() - 0.8) * 1000 + stable_eq(cs2, LOAD_TG), (st[:, 2].mean() - 0.8) * 1000 + stable_eq(cs2, LOAD_TR), (st[:, 2].mean() - 0.8) * 1000 + stable_eq(c_saved, LOAD_TG)))
for nm, O, lv in (('train hold', sample(mtr, To, 400), LOAD_TR), ('target hold', sample(mtg, Go, 400), LOAD_TG)):
    print(f'{nm}: settling shift original {stable_eq(curve(W, O), lv):+.2f} mm, saved {stable_eq(curve(Wsaved, O), lv):+.2f} mm, new {stable_eq(curve(W2c, O), lv):+.2f} mm')
ex = policy_act(W2c, To[:, :76].reshape(-1, 60)) - policy_act(W, To[:, :76].reshape(-1, 60))
print('pre-contact (t<76, all train eps): max |action change| %.4f, mean %.5f' % (np.abs(ex).max(), np.abs(ex).mean()))
```