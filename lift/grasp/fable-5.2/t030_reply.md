HYPOTHESIS: the cube is roughly three times heavier in the target environment; the policy under-reaches towards the cube laterally and forward by a fixed fraction, so far-side cubes are met with a finger on or beside them and near cubes are pinched behind the grip site; the heavy cube turns these into jams, stalls and pivot-out drops, and held cubes also sag under the extra load.

The path analysis shows the two uses of the g2c y reading are carried by different first-layer units: the per-unit lateral effects and lift effects are uncorrelated (-0.01), single-unit effects add up to the full effect (2.05 vs 2.01 mm per step; +0.19 vs +0.20 on a1), the lateral effect is spread over many units (the top 30 carry 68%) and the lift suppression sits mostly in other units (87, 125, 3, 173, 158, 111 and others with low lateral rank). So I can give a corrected cube-y reading only to the units that drive lateral placement. I will now select those units by a fixed rule from the causal measurements (meaningful share of the lateral effect, small share of the lift and gripper effects), report how much of the lateral effect and of the lift effect the set carries, and then build the selective edit in memory and test it: the lateral equilibrium on approach states for far-side and near-side cubes, the lift command on pre-lift and stall states, and the gripper command. The selective edit is worth pursuing if it moves the lateral equilibrium as the full remap did while leaving the pre-lift lift command for far-side cubes essentially unchanged.

```python
# additional per-unit effects of the g2c y reading: gripper command in approach (closing trigger) and vertical joints in approach
lat_share = latA / latA.sum()
lift_share = effG[:, 1] / effG[:, 1].sum()
grip_app = effA[:, 7]                       # effect on a7 in approach states (+5 mm)
vert_app = np.abs(effA[:, [1, 3, 5]]).sum(axis=1)

# selection rule (fixed, from causal measurements): unit carries a meaningful share of the lateral effect and
# its share of the lift effect is less than a third of its lateral share
sel = (lat_share > 0.004) & (np.abs(lift_share) < lat_share / 3)
U = np.where(sel)[0]
f = lat_share[U].sum(); l = lift_share[U].sum()
print('selected units: %d ; share of lateral effect carried f = %.3f ; share of lift effect carried = %+.3f ; sum |lift share| = %.3f' % (len(U), f, l, np.abs(lift_share[U]).sum()))
print('  effect of these units on a7 in approach (+5 mm): %+.4f of total %+.4f ; on |a1|+|a3|+|a5| in approach: %.4f of total %.4f' % (grip_app[U].sum(), fullA[7], vert_app[U].sum(), vert_app.sum()))
print('  units:', U.tolist())
rest = np.where(~sel)[0]
print('unselected units: lateral share %.3f, lift share %+.3f' % (lat_share[rest].sum(), lift_share[rest].sum()))

def selective_y_edit(Wd, units, gprime, y0=-0.0145):
    """units read g2c y as g2c_y + (gprime-1)*(cube_y - y0): corrected lateral error w.r.t. a cube displaced further from the preferred position"""
    Wn = {k: v.copy() for k, v in Wd.items()}
    k = (gprime - 1.0)
    Wn['W0'][units, 1] += Wd['W0'][units, 8] * k * sd[1] / sd[8]
    Wn['b0'][units] += Wd['W0'][units, 8] * k * (mu[1] - y0) / sd[8]
    return Wn

print('\nselective edit: lateral equilibrium (approach states) and pre-lift lift command')
for g_eff in [1.3, 1.4, 1.5]:
    gp = 1 + (g_eff - 1) / f
    Wn = selective_y_edit(W, U, gp)
    ef, en = eq_offset(Wn, far), eq_offset(Wn, near)
    pred_f = 0.615 * (g_eff - 1) * (far[:, 1].mean() + 0.0145)
    a = np.clip(act_raw(Wn, PL), -1, 1); ao = np.clip(act_raw(W, PL), -1, 1)
    farm = To[PLe, 0, 1] > 0.015; vfar = To[PLe, 0, 1] > 0.025
    a6 = np.clip(act_raw(Wn, S6), -1, 1).mean(axis=0); a6o = np.clip(act_raw(W, S6), -1, 1).mean(axis=0)
    print(f' effective g={g_eff} (unit-level factor {gp:.3f}): far-side equilibrium shift {ef*1000:+.1f} mm (full remap law {pred_f*1000:+.1f}), near-side {en*1000:+.1f} mm'
          f' | pre-lift a1 far-side {a[farm,1].mean():+.3f} (orig {ao[farm,1].mean():+.3f}), cube y>25mm {a[vfar,1].mean():+.3f} (orig {ao[vfar,1].mean():+.3f}), all {a[:,1].mean():+.3f} (orig {ao[:,1].mean():+.3f})'
          f' | a7>0 {(a[:,7]>0).mean():.3f} (orig {(ao[:,7]>0).mean():.3f}) | ep6 stall a1 {a6[1]:+.3f} (orig {a6o[1]:+.3f})')
```