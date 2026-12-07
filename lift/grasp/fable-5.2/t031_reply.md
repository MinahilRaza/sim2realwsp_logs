HYPOTHESIS: the cube is roughly three times heavier in the target environment; the policy under-reaches towards the cube laterally and forward by a fixed fraction, so far-side cubes are met with a finger on or beside them and near cubes are pinched behind the grip site; the heavy cube turns these into jams, stalls and pivot-out drops, and held cubes also sag under the extra load.

The selective edit behaves as intended on the lift side: with only the selected units given the corrected reading, the pre-lift lift command for far-side cubes is unchanged (-0.004 vs +0.004 originally; -0.163 vs -0.156 for the most extreme cubes) and the gripper command is unchanged. But my rule was too strict: the 15 selected units carry only 27% of the lateral effect, so the unit-level factor has to be large (2.1 to 2.9), the units start to saturate and the equilibrium shift falls short of the target (6.8 mm instead of 8.8 mm at an effective factor of 1.4). I will relax the rule so that the set carries most of the lateral effect while the net lift effect it carries stays small, and tabulate a handful of rule variants by their causal statistics only (number of units, share of lateral effect, net and absolute share of lift effect, share of gripper-trigger effect), then pick the rule by those statistics before building any weights. A set carrying roughly two thirds of the lateral effect with a net lift share under about 0.15 would let the unit-level factor stay near 1.6 and keep the units in their linear range.

```python
# per-unit effect of the g2c y reading on the gripper command and on a3/a5 at grasp states, for completeness
grip_share = effG[:, 7] / (np.abs(effG[:, 7]).sum() + 1e-12)
a7app_share = effA[:, 7] / effA[:, 7].sum()

rules = {
    'A: lat>0.004, |lift|<lat/3 (previous)': (lat_share > 0.004) & (np.abs(lift_share) < lat_share / 3),
    'B: lat>0.002, |lift|<lat/2': (lat_share > 0.002) & (np.abs(lift_share) < lat_share / 2),
    'C: lat>0.002, |lift|<lat': (lat_share > 0.002) & (np.abs(lift_share) < lat_share),
    'D: lat>0.001, |lift|<1.5 lat': (lat_share > 0.001) & (np.abs(lift_share) < 1.5 * lat_share),
    'E: lat>0.001, |lift|<2 lat': (lat_share > 0.001) & (np.abs(lift_share) < 2.0 * lat_share),
}
print('rule | n units | lateral share f | net lift share | sum |lift share| | share of approach a7 effect | lateral share with negative sign inside set')
sets = {}
for name, m in rules.items():
    Uu = np.where(m)[0]; sets[name[0]] = Uu
    print(f' {name:40s} | {len(Uu):3d} | {lat_share[Uu].sum():.3f} | {lift_share[Uu].sum():+.3f} | {np.abs(lift_share[Uu]).sum():.3f} | {a7app_share[Uu].sum():+.3f} | {lat_share[Uu][lat_share[Uu] < 0].sum():+.3f}')
print('total: units with lateral share > 0.001:', (lat_share > 0.001).sum(), ' carrying', lat_share[lat_share > 0.001].sum().round(3))
print('units with negative lateral share:', (lat_share < 0).sum(), 'sum', lat_share[lat_share < 0].sum().round(4))

# linearity of the lateral units: how far is the g2c-y reading from saturating them? distribution of |pre-activation| on approach states
x = normalize(SA); pre0 = x @ W0o.T + b0o
for k in ['A', 'C', 'E']:
    Uu = sets[k]
    print(f' rule {k}: median |pre0| of set on approach states {np.median(np.abs(pre0[:, Uu])):.2f}; frac |pre0|>1.5: {(np.abs(pre0[:, Uu]) > 1.5).mean():.2f}; typical added pre-activation for 10 mm of extra perceived offset: {np.abs(W0o[Uu, 8]).mean() * 0.010 / sd[8]:.2f}')
```