HYPOTHESIS: the cube is roughly three times heavier in the target environment; the policy under-reaches towards the cube in both horizontal directions by a fixed fraction (gripper y at arrival = 0.615 x cube y - 5.6 mm, residual 1.5 mm; g2c x at lift-off = 0.43 x cube x - 6.9 mm), which the light cube tolerates because the closing fingers push it into the hand, but the heavy cube turns the lateral miss (up to 17 mm) into jams and stalls and the forward miss (down to -20 mm) into pinch grasps that pivot out; held cubes also sag under the extra load.

The regressions give a tight calibration law. Laterally the gripper covers only 61.5% of the cube's displacement from a preferred position near y = -14.5 mm (correlation 0.97, residual 1.5 mm), so g2c y at arrival ranges from -6 mm for near-side cubes to +17 mm for far-side cubes; the same law holds in the target before contact (deviations within 2.7 mm). The fingers then centre the cube (g2c y at lift-off within about 2.5 mm), which is exactly the step a heavy cube resists. In x the offset at lift-off is 0.43 x cube x - 6.9 mm with more scatter (6.4 mm), and held cubes drift to y of about -14 mm, confirming the preferred position. This is a gain error in how the cube position is used, so the natural repair is to expand the policy's reading of the cube position about the preferred point, by a first-layer edit, so the gripper lands closer to the cube. The risk is in the grasp and hold, where the reading stays offset although the cube is centred. I will now build such input remaps in memory (nothing saved) and test with forward passes: the shift of the lateral equilibrium on approach states, and the changes in lift and gripper commands on recorded grasp and hold states, for several expansion factors.

```python
sd = np.sqrt(NORM['obs_var'] + NORM['epsilon']); mu = NORM['obs_mean']

def remap_weights(Wd, T, c):
    """Weights equivalent to feeding obs' = T obs + c (raw units) to the network Wd (valid while input clipping is inactive)."""
    Tn = (T * sd[None, :]) / sd[:, None]            # diag(1/sd) T diag(sd)
    cn = (T @ mu + c - mu) / sd
    Wn = {k: v.copy() for k, v in Wd.items()}
    Wn['W0'] = Wd['W0'] @ Tn
    Wn['b0'] = Wd['b0'] + Wd['W0'] @ cn
    return Wn

def cube_remap(gx=1.0, gy=1.0, x0=0.016, y0=-0.0145, dx=0.0, dy=0.0):
    """perceived cube = p0 + g (cube - p0) + d, applied consistently to cube_pos and gripper_to_cube_pos (x and y)."""
    T = np.eye(60); c = np.zeros(60)
    # cube x (obs 0): x' = x0 + gx (x - x0) + dx ; g2c x (obs 7): gx' = g2c + (x' - x) = g2c + (gx-1) x + (1-gx) x0 + dx
    T[0, 0] = gx; c[0] = (1 - gx) * x0 + dx
    T[7, 0] = (gx - 1); c[7] = (1 - gx) * x0 + dx
    T[1, 1] = gy; c[1] = (1 - gy) * y0 + dy
    T[8, 1] = (gy - 1); c[8] = (1 - gy) * y0 + dy
    return T, c

# sanity: remapped weights on raw obs == original weights on remapped obs
T, c = cube_remap(gx=1.3, gy=1.3)
Wt = remap_weights(W, T, c)
chk = To[:5].reshape(-1, 60)
print('equivalence check, max abs action diff:', np.abs(act_raw(Wt, chk) - act_raw(W, chk @ T.T + c)).max())
print('max |normalized input| in data (clip is 10):', np.abs(normalize(np.concatenate([To.reshape(-1, 60), Go.reshape(-1, 60)]))).max(axis=0)[[0, 1, 7, 8]])

# (a) approach: lateral equilibrium for far-side cubes (cube y > 15 mm) and near-side cubes (cube y < -15 mm)
def eq_offset(Wd, S, ds=np.arange(-0.012, 0.0281, 0.004)):
    vals = np.array([lat_drive(Wd, shift_eef_lateral(S, d))[0].mean() for d in ds])
    # zero crossing by linear interpolation
    for i in range(len(ds) - 1):
        if vals[i] > 0 >= vals[i + 1]:
            return ds[i] + (ds[i + 1] - ds[i]) * vals[i] / (vals[i] - vals[i + 1])
    return np.nan

late = (SA[:, 9] > -0.09)      # later part of approach
far = SA[late & (SA[:, 1] > 0.015)][:80]; near = SA[late & (SA[:, 1] < -0.015)][:80]
print('\nfar-side cubes: n %d mean cube y %.1f mm mean g2c y %.1f mm | near-side: n %d mean cube y %.1f mean g2c y %.1f' % (len(far), far[:, 1].mean()*1000, far[:, 8].mean()*1000, len(near), near[:, 1].mean()*1000, near[:, 8].mean()*1000))
for gy_ in [1.0, 1.2, 1.3, 1.4, 1.6]:
    Wt = remap_weights(W, *cube_remap(gy=gy_))
    ef, en = eq_offset(Wt, far), eq_offset(Wt, near)
    pred_f = 0.615 * (gy_ - 1) * (far[:, 1].mean() + 0.0145); pred_n = 0.615 * (gy_ - 1) * (near[:, 1].mean() + 0.0145)
    print(f' g_y={gy_:.1f}: equilibrium gripper displacement far-side {ef*1000:+5.1f} mm (calibration law predicts {pred_f*1000:+5.1f}) -> g2c y {((far[:,8].mean()-ef)*1000):+5.1f} | near-side {en*1000:+5.1f} mm (pred {pred_n*1000:+5.1f}) -> g2c y {((near[:,8].mean()-en)*1000):+5.1f}')
```