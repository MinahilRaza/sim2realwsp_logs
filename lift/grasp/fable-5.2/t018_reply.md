HYPOTHESIS: the cube is roughly three times heavier in the target environment; the policy's grasps end with the cube systematically behind the grip site in x (mean -7.7 mm, spread 10.5 mm) because it closes while still travelling outward, and with the heavy cube the tolerable offset shrinks from about 16 mm to about 12 mm, so more grasps pivot and drop; held cubes additionally sag under the extra static load.

The last run confirms that grasp offset drives drops in both environments: in training no attempt with |g2c x| below 4 mm dropped (0 of 23) while 8 of 27 with offsets of 16 mm or more did, and in the target 3 of 9 attempts in the 12-16 mm band dropped where training had 0 of 15. The offset is strongly biased: the 10th, 50th and 90th percentiles of g2c x at lift-off are -20.6, -7.8 and +6.8 mm, while y is centred (mean 0.2 mm, spread 2.5 mm). So two things could be adapted in the policy: where it places the gripper relative to the cube in x, and the static lift effort while carrying. Before deciding I need the signed picture: how tilt and drops depend on the sign of the x offset (to locate the best-centred grasp), and whether the approach in y is also off when the fingertips reach the cube top, since episodes 6 and 16 began with a finger landing on the cube. I will tabulate tilt and drops against signed g2c x for both data sets and the lateral offsets at the moment the fingertips reach cube-top height. A clear minimum of tilt near a specific signed offset would tell me how far to shift the policy's reading of the cube position.

```python
aT['env'] = 'train'; aG['env'] = 'target'
print('signed g2c x at lift-off vs outcome (mm bins):')
print('   bin (mm)   | TRAIN n dropped  median max tilt  median tilt after 100 steps | TARGET n dropped median max tilt')
def tilt_after(O, row, k=100):
    t = int(row.t) + k
    return tilt_deg(O[int(row.ep), min(t, 499), 3:7]) if row.dur > k else np.nan
aT['tilt100'] = [tilt_after(To, r) for r in aT.itertuples()]
aG['tilt100'] = [tilt_after(Go, r) for r in aG.itertuples()]
edges = [-40, -20, -16, -12, -8, -4, 0, 4, 8, 12, 20]
for lo, hi in zip(edges[:-1], edges[1:]):
    mt = (aT.gx * 1000 >= lo) & (aT.gx * 1000 < hi); mg = (aG.gx * 1000 >= lo) & (aG.gx * 1000 < hi)
    s = f' [{lo:+4d},{hi:+4d}) | {mt.sum():3d} {aT[mt].dropped.sum():3d}  {aT[mt].tilt_max.median() if mt.sum() else float("nan"):6.1f}  {aT[mt].tilt100.median() if mt.sum() else float("nan"):6.1f}'
    s += f' | {mg.sum():3d} {aG[mg].dropped.sum():3d}  {aG[mg].tilt_max.median() if mg.sum() else float("nan"):6.1f}  {aG[mg].tilt100.median() if mg.sum() else float("nan"):6.1f}'
    print(s)

# quadratic fit of tilt after 100 steps vs signed gx (train, held >100 steps): location of the minimum
ok = aT.tilt100.notna() & (aT.tilt0 < 12)
c = np.polyfit(aT.gx[ok] * 1000, aT.tilt100[ok], 2)
print('\ntrain: tilt after 100 steps ~ %.4f gx^2 + %.4f gx + %.3f (gx in mm); minimum at gx = %.2f mm (n=%d)' % (c[0], c[1], c[2], -c[1] / (2 * c[0]), ok.sum()))
okg = aG.tilt100.notna()
cg = np.polyfit(aG.gx[okg] * 1000, aG.tilt100[okg], 2)
print('target: tilt after 100 steps ~ %.4f gx^2 + %.4f gx + %.3f; minimum at gx = %.2f mm (n=%d)' % (cg[0], cg[1], cg[2], -cg[1] / (2 * cg[0]), okg.sum()))

# approach alignment when fingertips reach cube-top height: first step where g2c z > -0.032 (first approach only)
def approach_stats(O):
    rows = []
    for e in range(O.shape[0]):
        gz = O[e, :, 9]
        t = np.argmax(gz > -0.032)
        o = O[e, t]
        yaw = yaw_deg(o[3:7]) % 90
        half = (O[e, 20, 2] - 0.80)
        ext = half * (abs(np.cos(np.radians(yaw))) + abs(np.sin(np.radians(yaw))))   # half-extent of cube footprint along an axis
        rows.append(dict(ep=e, t=t, gx=o[7], gy=o[8], gz=o[9], opening=o[56] - o[57], ext=ext, vx=(O[e, t + 1, 45] - O[e, t, 45]), vy=(O[e, t + 1, 46] - O[e, t, 46]), vz=(O[e, t + 1, 47] - O[e, t, 47])))
    return pd.DataFrame(rows)
pT, pG = approach_stats(To), approach_stats(Go)
print('\nat fingertip-reaches-cube-top (g2c z = -32 mm), first approach, TRAIN 100 eps:')
print(pT[['t', 'gx', 'gy', 'opening', 'ext', 'vx', 'vy', 'vz']].describe().loc[['mean', 'std', 'min', 'max']].round(4).to_string())
print(' finger clearance in y = opening/2 - |gy| - cube half extent: mean %.4f, min %.4f, n negative %d' % ((pT.opening / 2 - pT.gy.abs() - pT.ext).mean(), (pT.opening / 2 - pT.gy.abs() - pT.ext).min(), ((pT.opening / 2 - pT.gy.abs() - pT.ext) < 0).sum()))
print(' target eps 6,15,16:'); print(pG.loc[[6, 15, 16, 18]].round(4).to_string())
```