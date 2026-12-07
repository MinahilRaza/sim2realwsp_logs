HYPOTHESIS: the cube is roughly three times heavier in the target environment; the policy under-reaches towards the cube laterally (its lateral aim is pulled towards a preferred hand position) and forward, so far-side cubes are met with a finger on or beside them and near cubes are pinched behind the grip site; the heavy cube turns these into jams, stalls and pivot-out drops, and held cubes also sag under the extra load.

The clearance model says how much correction is needed: 19 of the 100 training arrivals have negative finger clearance today, an effective gain correction of 1.2 leaves 6, 1.3 leaves 1, a pure shift of 9 mm leaves 7, and 1.2 combined with a 4-6 mm shift leaves 1. But a correction that depends on the cube's own y softens or reverses the lateral pull once the cube moves with the hand, and I could not separate the closing-trigger effect from the lateral units cleanly (only 12 units and 25% of the lateral effect survive that criterion). A different lever avoids the in-hand feedback problem: the under-reach exists because the lateral command also depends on the absolute hand position (about 0.145 of the 0.31 mm per step per mm pull comes from the gripper-y reading alone), so reducing how strongly the first layer reads gripper y about the preferred position weakens that pull without adding any cube-dependent term and lowers, not raises, the loop gain. I will now measure the baseline lateral stiffness in the hand and in steady hold by rigidly displacing hand and cube, and then compare three candidate lateral edits on the same probes: reduced gripper-y reading, constant shift of the cube-y reading, and the selective gain correction at 1.2.

```python
def shift_rigid_lateral(obs, dy):
    """move gripper AND cube sideways by dy (cube stays in the hand): joints 0 and 2, eef, cube; g2c unchanged"""
    out = shift_eef_lateral(obs, dy)
    dp = out[:, 45:48] - obs[:, 45:48]
    out[:, 7:10] = obs[:, 7:10]
    out[:, 0:3] = obs[:, 0:3] + dp
    return out

def lat_drive_J(Wd, S, Jrow):
    a = np.clip(act_raw(Wd, S), -1, 1)[:, :7]
    return ((a * ss_gain * Jrow).sum(axis=1) * 1000).mean()

Jy_hold = np.mean([jac(s[10:17])[1] for s in HT[:40]], axis=0)
HTs = HT[:300]

def lateral_profile(Wd, S, Jrow, ds=(-0.02, -0.01, 0.0, 0.01, 0.02, 0.03)):
    v = np.array([lat_drive_J(Wd, shift_rigid_lateral(S, d), Jrow) for d in ds])
    slope = np.polyfit(np.array(ds) * 1000, v, 1)[0]
    # zero crossing
    zc = np.nan
    for i in range(len(ds) - 1):
        if v[i] > 0 >= v[i + 1]:
            zc = ds[i] + (ds[i + 1] - ds[i]) * v[i] / (v[i] - v[i + 1])
    return v, slope, zc

def eefy_reading_edit(Wd, beta, y0=-0.0145):
    """perceived gripper y = y0 + (1-beta) (eef_y - y0): weaker reading of the absolute lateral hand position"""
    T = np.eye(60); c = np.zeros(60)
    T[46, 46] = 1 - beta; c[46] = beta * y0
    return remap_weights(Wd, T, c)

def shift_edit_full(Wd, d):
    """perceived cube is d further in +y (cube y and g2c y readings), all units"""
    return remap_weights(Wd, *cube_remap(dy=d))

fC = lat_share[sets['C']].sum()
cands = {
    'orig': W,
    'eef-y reading x0.5': eefy_reading_edit(W, 0.5),
    'eef-y reading x0.0': eefy_reading_edit(W, 1.0),
    'cube-y shift +6 mm (all units)': shift_edit_full(W, 0.006),
    'selective C gain 1.2': selective_y_edit(W, sets['C'], 1 + 0.2 / fC),
}
print('lateral probes. equilibrium shift = gripper displacement towards the cube at which lateral drive vanishes (approach states)')
for name, Wn in cands.items():
    ef, en = eq_offset(Wn, far), eq_offset(Wn, near)
    v_ih, s_ih, z_ih = lateral_profile(Wn, IH, Jy_h)
    v_h, s_h, z_h = lateral_profile(Wn, HTs, Jy_hold)
    print(f'\n{name}')
    print(f'  approach: far-side shift {ef*1000:+.1f} mm, near-side {en*1000:+.1f} mm')
    print(f'  in hand, far-side cube (pre-lift): drive at recorded {v_ih[2]:+.2f} mm/step; slope vs rigid lateral displacement {s_ih:+.3f} per mm (negative = stable)')
    print(f'  steady hold: drive at recorded {v_h[2]:+.3f}; slope {s_h:+.3f} per mm; equilibrium displacement {z_h*1000 if z_h==z_h else float("nan"):+.1f} mm')
```