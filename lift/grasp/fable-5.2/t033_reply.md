HYPOTHESIS: the cube is roughly three times heavier in the target environment; the policy under-reaches towards the cube laterally and forward by a fixed fraction, so far-side cubes are met with a finger on or beside them and near cubes are pinched behind the grip site; the heavy cube turns these into jams, stalls and pivot-out drops, and held cubes also sag under the extra load.

The comparison shows the selective edit does what the full remap cannot (pre-lift lift command for far-side cubes -0.016 against +0.254 for the full remap, steady-hold actions unchanged) but it also exposed two problems I must respect. First, with an effective factor of 1.4 the lateral drive while a far-side cube is in the hand changes sign (from -4.4 to +1.5 mm per step), meaning the hand would carry the cube away from its preferred position: the corrected reading depends on the cube's own y, which moves with the hand, so the correction must stay below the in-hand pull (roughly a factor of 1.2 to 1.25). Second, the corrected reading advances the gripper closing trigger by about 4 steps on recorded states, so units that feed the closing trigger must be excluded. I will now quantify what smaller corrections buy: using the 100 training arrivals, the number of episodes with negative finger clearance for several combinations of gain correction and constant shift; and for those combinations the in-hand and steady-hold lateral equilibrium and its stability, measured by rigidly displacing hand and cube sideways. I will also redo the unit selection with the closing-trigger criterion added.

```python
# (1) predicted finger clearance at arrival for the 100 training initial states under lateral corrections
y_arr = To[:, 0, 1]; gy_o = pT.gy.values; ext = pT.ext.values; half_open = pT.opening.values / 2
def clearance_stats(g, d, y0=-0.0145):
    gy_n = gy_o - 0.615 * ((g - 1) * (y_arr - y0) + d)
    cl = half_open - np.abs(gy_n) - ext
    return (cl < 0).sum(), (cl < 0.002).sum(), np.abs(gy_n).max() * 1000, gy_n.min() * 1000, gy_n.max() * 1000
print('predicted arrival clearance over the 100 training initial states (count of negative clearance; target data: trouble in 3 of 4 such episodes)')
print('  g_eff  shift d(mm) | n clearance<0 | n clearance<2mm | max |g2c y| | range of g2c y (mm)')
for g, d in [(1.0, 0), (1.2, 0), (1.25, 0), (1.3, 0), (1.4, 0), (1.0, 0.006), (1.0, 0.009), (1.15, 0.004), (1.2, 0.004), (1.2, 0.006), (1.25, 0.005)]:
    s = clearance_stats(g, d)
    print(f'  {g:.2f}   {d*1000:4.1f}       | {s[0]:3d} | {s[1]:3d} | {s[2]:5.1f} | [{s[3]:+.1f}, {s[4]:+.1f}]')

# (2) unit selection with the closing-trigger criterion: also exclude units carrying the g2c-y -> a7 effect in the approach
selC2 = (lat_share > 0.002) & (np.abs(lift_share) < lat_share) & (np.abs(a7app_share) < lat_share)
U2 = np.where(selC2)[0]
print('\nrule C2 (lat>0.002, |lift share|<lat share, |approach a7 share|<lat share): n=%d, lateral share %.3f, net lift share %+.3f, approach a7 share %+.3f' % (len(U2), lat_share[U2].sum(), lift_share[U2].sum(), a7app_share[U2].sum()))
selC3 = (lat_share > 0.002) & (np.abs(lift_share) < lat_share) & (np.abs(a7app_share) < lat_share / 2)
U3 = np.where(selC3)[0]
print('rule C3 (as C2 but |approach a7 share|<lat share/2): n=%d, lateral share %.3f, net lift share %+.3f, approach a7 share %+.3f' % (len(U3), lat_share[U3].sum(), lift_share[U3].sum(), a7app_share[U3].sum()))

# which units carry the a7 effect in approach?
oa7 = np.argsort(-np.abs(effA[:, 7]))
print('top units for g2c y -> a7 in approach:', [(int(u), round(float(effA[u, 7]), 4), round(float(lat_share[u]), 4)) for u in oa7[:12]])
```