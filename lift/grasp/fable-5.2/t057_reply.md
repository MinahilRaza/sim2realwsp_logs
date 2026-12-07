HYPOTHESIS: the cube is about three times heavier in the target environment; a heavy cube that a finger lands on does not yield or centre, so it stays about 10 mm off-centre in the closed hand, and the joint-1 component of the policy's sideways-reach reflex presses the hand down instead of lifting (stall and jams); the weight also loads the arm in every hold, and tipped cubes freeze the policy.

The rank-1 output edit behaves as predicted where the offset is small: in normal holds the joint-1 response to the y offset goes from +0.090 to about zero per 5 mm, and the approach is untouched (raw joint-1 output stays above 0.88, so it remains clipped at 1). But in the stall and jam states it removes only about 60% of the response. The y-offset signal travels along a somewhat different hidden direction when the offset is already large (cosine 0.76–0.87 with the average direction), so the drive rises only to +0.095 in the stall and stays negative in the jams. It also perturbs joint 1 by 0.08 on average in normal holds, which I would rather avoid. So a single output direction is too blunt. I will localise the pathway one layer earlier: for each first-layer unit, how much of the joint-1 response to the y offset it carries in closed-gripper states (including the recorded stall and jam states), against how much of the sideways response (joint 2) it carries during the approach. If a small set of units carries the closed-hand joint-1 response but little of the approach alignment, their y-offset input weights are the precise place to edit.

```python
def upper(Wx, h0):
    h1 = np.tanh(h0 @ Wx['W1'].T + Wx['b1'])
    return np.clip(h1 @ Wx['W2'].T + Wx['b2'], -1, 1), h1 @ Wx['W2'].T + Wx['b2']

sd8 = np.sqrt(NORM['obs_var'][8] + NORM['epsilon'])
def unit_contrib(O, out_idx, eps=0.02):
    """per first-layer unit: d(raw output)/d(g2c y in mm) carried by that unit, averaged over states (finite differences on h0)."""
    x, pre0, h0, pre1, h1, out = policy_forward(W, O)
    sens = (1 - h0 ** 2) * (W['W0'][:, 8] / sd8 / 1000)[None, :]        # d h0_j / d gy(mm)
    base_raw = upper(W, h0)[1]
    C = np.zeros((256, len(out_idx)))
    for j in range(256):
        hp = h0.copy(); hp[:, j] += eps
        dr = (upper(W, hp)[1] - base_raw) / eps                           # d raw out / d h0_j
        C[j] = (sens[:, j:j + 1] * dr[:, out_idx]).mean(0)
    return C, sens.mean(0)

# state sets
train_closed_off = gy_shift(sample(mtr, To, 400), 0.008)        # training holds with an imposed +8 mm in-hand offset
sets_c = {'train hold': sample(mtr, To, 400), 'train hold, gy+8mm': train_closed_off, 'ep6 stall': grp['ep6 stall'][::3],
          'ep16 jam': grp['ep16 jam'][::3], 'ep18 jam': grp['ep18 jam'][::3], 'approach': grp['approach t=30-75'][::4], 'pre-close': grp['pre-close t=76-84'][::3]}
C = {}
for nm, O in sets_c.items():
    C[nm], _ = unit_contrib(O, [0, 1, 2, 4])
    tot = C[nm].sum(0)
    print(f'{nm:20s}: summed unit contributions per mm: a0 {tot[0]:+.4f} a1 {tot[1]:+.4f} a2 {tot[2]:+.4f} a4 {tot[3]:+.4f}')

a1c = np.mean([C[k][:, 1] for k in ('train hold, gy+8mm', 'ep6 stall', 'ep16 jam', 'ep18 jam')], axis=0)
order = np.argsort(-np.abs(a1c))
print('\ntop first-layer units for the closed-hand a1 response to g2c y (per mm): unit | W0[j,8] | a1 contrib: hold, hold+8, stall, jam16, jam18 | a2 contrib: approach, pre-close, hold | a0 contrib approach')
for j in order[:20]:
    print(f'  unit {j:3d} | w8 {W["W0"][j,8]:+.3f} | a1: {C["train hold"][j,1]:+.4f} {C["train hold, gy+8mm"][j,1]:+.4f} {C["ep6 stall"][j,1]:+.4f} {C["ep16 jam"][j,1]:+.4f} {C["ep18 jam"][j,1]:+.4f} | a2: {C["approach"][j,2]:+.4f} {C["pre-close"][j,2]:+.4f} {C["train hold"][j,2]:+.4f} | a0 app {C["approach"][j,0]:+.4f}')
cum = np.cumsum(a1c[order]) / a1c.sum()
print('cumulative share of the closed-hand a1 response by top-k units: k=5 %.2f, 10 %.2f, 20 %.2f, 40 %.2f, 80 %.2f' % (cum[4], cum[9], cum[19], cum[39], cum[79]))
print('share of positive vs negative contributions: sum pos %.4f, sum neg %.4f, total %.4f' % (a1c[a1c > 0].sum(), a1c[a1c < 0].sum(), a1c.sum()))
```