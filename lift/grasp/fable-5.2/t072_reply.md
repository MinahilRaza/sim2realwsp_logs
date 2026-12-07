HYPOTHESIS: the cube is about three times heavier in the target environment; it is clamped off-centre between asymmetric fingers (a configuration absent from training, where the light cube centres itself), and the policy's extrapolated responses to both the off-centre cube reading and the asymmetric finger readings press the hand down instead of lifting (stall and jams); the weight also loads the arm in every hold, and tipped cubes freeze the policy on an out-of-range tilt reading.

The finger readings carry a second, equally large effect of the same physics. With the saved edit, imposing a 10 mm finger midpoint offset on training holds (cube still between the fingers) lowers the vertical drive by 0.12, about 6 mm of hold height. Showing the policy symmetric fingers in the recorded states raises the stall drive from +0.221 to +0.344 (settling at 55.8 mm instead of 47.5 mm), the tilted jam from +0.261 to +0.457, and turns the other jam from -0.015 to +0.114. Training holds are unaffected (change 0.010), because training fingers are symmetric to within 0.7 mm. So the policy's dependence on finger asymmetry is pure extrapolation that only matters once the heavy cube stays off-centre.

The clean statement of the fix is an invariance. In a closed hand, where the cube and fingers sit along the finger axis relative to the hand should not matter, so the first layer should read two invariants: the opening (from the finger columns) and the cube offset relative to the finger midpoint. G1 supplies the second; I will now add the first (S1) by replacing the two finger columns with their symmetric part. I will verify the invariance explicitly (shifting cube and fingers together must leave actions unchanged), rerun the battery and time-window comparison against the currently saved edit, and save only if the stall, jam and frozen numbers improve with training-side changes still small.

```python
def build2(Wb, alpha=0.5, tilt_scale=0.0, m=1.0, unit=125, sym=1.0):
    Wn = {k: v.copy() for k, v in Wb.items()}
    W0o = Wb['W0']; b0 = Wb['b0'].copy()
    # E1: tilt reading scaled around the upright value 0
    for k in (3, 4):
        Wn['W0'][:, k] = tilt_scale * W0o[:, k]
        b0 = b0 + (1 - tilt_scale) * W0o[:, k] * (0.0 - mu[k]) / sd[k]
    w56, w57, w8 = W0o[:, 56], W0o[:, 57], W0o[:, 8]
    # S1: finger columns read only the half-opening h = (q1 - q2)/2 (q1 -> h, q2 -> -h); sym=1 full, 0 none
    kk = 0.5 * (w56 / sd[56] - w57 / sd[57])
    c56_sym = kk * sd[56]; c57_sym = -kk * sd[57]
    db_sym = kk * (mu[56] - mu[57]) - (c56_sym * 0 + 0)          # constant so that symmetric fingers reproduce the original exactly
    # original: w56*(q1-mu56)/sd56 + w57*(q2-mu57)/sd57 ; new: c56_sym*x56 + c57_sym*x57 + const
    # const = kk*(mu56 - mu57) - w56*mu56/sd56 - w57*mu57/sd57 ; the last two terms are what x56, x57 would have carried: express as bias difference
    const_new = kk * (mu[56] - mu[57]) - w56 * mu[56] / sd[56] - w57 * mu[57] / sd[57]
    const_carried = -(c56_sym * mu[56] / sd[56]) - (c57_sym * mu[57] / sd[57])     # what the new columns contribute through the normalisation means
    db_sym = const_new - const_carried - (-(w56 * mu[56] / sd[56]) - (w57 * mu[57] / sd[57]) - (-(w56 * mu[56] / sd[56]) - (w57 * mu[57] / sd[57])))
    c56 = (1 - sym) * w56 + sym * c56_sym; c57 = (1 - sym) * w57 + sym * c57_sym
    b0 = b0 + sym * db_sym
    # G1: cube y offset read relative to the finger midpoint
    Wn['W0'][:, 56] = c56 + alpha * w8 * sd[56] / sd[8]
    Wn['W0'][:, 57] = c57 + alpha * w8 * sd[57] / sd[8]
    b0 = b0 + alpha * w8 * (mu[56] + mu[57]) / sd[8]
    Wn['b0'] = b0
    for i, c in C_LOAD.items():
        Wn['W2'][i, unit] = Wb['W2'][i, unit] + m * c / 2; Wn['b2'][i] = Wb['b2'][i] + m * c / 2
    return Wn

W2c = build2(W)
# check 1: sym=0 reproduces the saved edit
print('build2(sym=0) == saved:', all(np.allclose(build2(W, sym=0.0)[k], Wsaved[k]) for k in ('W0', 'b0', 'W2', 'b2')))
# check 2: equals the observation-level counterfactual (E1+F2 weights on symmetrised observations)
Otest = np.concatenate([classes['ep6 stall'], classes['target hold'], classes['closing/lift t=85-104'][:500]])
print('max |build2(obs) - (E1+F2)(symmetrised obs)| =', np.abs(policy_act(W2c, Otest) - policy_act(WE1F2, symmetrise(Otest))).max())
# check 3: symmetric fingers -> identical to saved edit
Osym = symmetrise(Otest, fix_gy=False)
print('max |build2 - saved| on states with exactly symmetric fingers =', np.abs(policy_act(W2c, Osym) - policy_act(Wsaved, Osym)).max())
# check 4: invariance to shifting cube+fingers together along the finger axis
for dsh in (0.005, 0.010, -0.010):
    O2 = Otest.copy(); O2[:, 56] += dsh; O2[:, 57] += dsh; O2[:, 8] -= dsh
    print(f'   shift cube+fingers by {dsh*1000:+.0f} mm: max |action change| new edit {np.abs(policy_act(W2c, O2) - policy_act(W2c, Otest)).max():.2e} | saved edit {np.abs(policy_act(Wsaved, O2) - policy_act(Wsaved, Otest)).max():.3f} | original {np.abs(policy_act(W, O2) - policy_act(W, Otest)).max():.3f}')

print('\nvertical drive: original -> saved (G1+E1+F2) -> new (G1+S1+E1+F2); mean |d arm a| of new vs original; a7>0')
for gn, O in classes.items():
    v0, a0_ = drive_and_grip(W, O); v1, a1_ = drive_and_grip(Wsaved, O); v2, a2_ = drive_and_grip(W2c, O)
    print(f'  {gn:28s}: {v0.mean():+.3f} -> {v1.mean():+.3f} -> {v2.mean():+.3f} | {np.abs(a2_[:,:7]-a0_[:,:7]).mean():.4f} | a7>0 {np.mean(a0_[:,7]>0):.2f} -> {np.mean(a2_[:,7]>0):.2f}')
cs2 = curve(W2c, st)
print('stall settles at: new %.1f mm (heavy cube), %.1f mm (light cube); saved %.1f mm' % ((st[:, 2].mean() - 0.8) * 1000 + stable_eq(cs2, LOAD_TG), (st[:, 2].mean() - 0.8) * 1000 + stable_eq(cs2, LOAD_TR), (st[:, 2].mean() - 0.8) * 1000 + stable_eq(c_saved, LOAD_TG)))
for nm, O, lv in (('train hold', sample(mtr, To, 400), LOAD_TR), ('target hold', sample(mtg, Go, 400), LOAD_TG)):
    print(f'{nm}: settling shift original {stable_eq(curve(W, O), lv):+.2f} mm, saved {stable_eq(curve(Wsaved, O), lv):+.2f} mm, new {stable_eq(curve(W2c, O), lv):+.2f} mm')
```