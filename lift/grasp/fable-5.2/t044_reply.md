HYPOTHESIS: the cube is heavier in the target environment (arm sag and faster in-hand rotation once held), but the last test could not confirm it because the free-space model does not extrapolate to the hold phase.

The free-space fit gives large and nearly identical residuals in both environments during holds (4.5 mrad per step on joint 5). That means the model is extrapolating badly: approach actions are a narrow, mostly saturated set, so the action coefficients are not identified there. The test was therefore uninformative rather than negative. I will redo it with the model fitted on training hold-phase steps, where actions vary richly, and then evaluate the residual on target hold-phase steps. If the cube is heavier, the target should show a consistent extra residual on the pitch joints (1, 3, 5) in the downward direction. I will convert it to end-effector sag using the measured relation between joint changes and gripper height in the data. A near-zero extra residual would refute "heavier cube" and point to friction or grip.

```python
Xa, Ya = collect(To, Ta, mtr)
Bh, *_ = lstsq(Xa, Ya, rcond=None)
ra = Ya - Xa @ Bh
print('train-hold fit: R2 per joint', (1 - ra.var(0) / Ya.var(0)).round(3), 'resid sd (mrad)', (ra.std(0) * 1000).round(3))
print('action gain (diag of B, mrad per unit action):', (np.diag(Bh[:7]) * 1000).round(2))
Xb, Yb = collect(Go, Ga, mtg)
rb = Yb - Xb @ Bh
print('target-hold residual mean (mrad/step):', (rb.mean(0) * 1000).round(4))
print('   in units of residual sd / sqrt(n):', (rb.mean(0) / (ra.std(0) / np.sqrt(len(rb)))).round(1))
print('   equivalent action offset (residual / gain):', (rb.mean(0) / np.diag(Bh[:7])).round(4))
# per-episode consistency of the target residual on joints 1, 3, 5
print('per target episode residual (mrad/step) joints 1,3,5 and equivalent action offset on j1:')
for i in range(20):
    m = np.zeros_like(mtg); m[i] = mtg[i]
    if m.sum() < 30: continue
    X, Y = collect(Go, Ga, m); r = (Y - X @ Bh).mean(0)
    print(f'  ep{i:2d} n={m.sum():4d}  j1 {r[1]*1000:+.4f} j3 {r[3]*1000:+.4f} j5 {r[5]*1000:+.4f} | a-equiv j1 {r[1]/Bh[1,1]:+.3f} j3 {r[3]/Bh[3,3]:+.3f} j5 {r[5]/Bh[5,5]:+.3f}')
# the same per training episode for spread (first 20)
vals = []
for i in range(100):
    m = np.zeros_like(mtr); m[i] = mtr[i]
    if m.sum() < 30: continue
    X, Y = collect(To, Ta, m); vals.append((Y - X @ Bh).mean(0))
vals = np.array(vals)
print('train per-episode residual: mean', (vals.mean(0) * 1000).round(4), 'sd', (vals.std(0) * 1000).round(4))

# vertical velocity of the gripper for a given action: regress d(eef z) per step on actions + joint vel in train hold, apply to target hold
def collect_z(O, A, mask):
    X = feats(O[:, :-1], A[:, :-1])[mask]
    Y = (O[:, 1:, 47] - O[:, :-1, 47])[mask]
    return X, Y
Xz, Yz = collect_z(To, Ta, mtr); bz, *_ = lstsq(Xz, Yz, rcond=None)
Xt, Yt = collect_z(Go, Ga, mtg)
print('eef z per step: train-hold fit R2', round(1 - (Yz - Xz @ bz).var() / Yz.var(), 3),
      '| target residual mean (mm/step)', round(float((Yt - Xt @ bz).mean() * 1000), 4),
      '| target actual mean dz', round(float(Yt.mean() * 1000), 4), 'train actual mean dz', round(float(Yz.mean() * 1000), 4))
```