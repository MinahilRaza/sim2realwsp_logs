HYPOTHESIS: the cube is about three times heavier in the target environment; it is clamped off-centre between asymmetric fingers (a configuration absent from training), and the policy's extrapolated responses to both the off-centre cube reading and the asymmetric finger readings press the hand down instead of lifting (stall and jams); the weight also loads the arm in every hold, and tipped cubes freeze the policy on an out-of-range tilt reading.

The submitted folder equals /work/best_2 and is reproduced exactly by the builder from the original weights; W1 and b1 are untouched. The comparison table gives the alternatives side by side:

| Fix | Stall settles at | Tilted jam drive | Frozen arm activity |
|---|---|---|---|
| Original | no stable lift | -0.067 | 0.06 |
| A: load feed-forward only | 37.7 mm (fails) | -0.046 | 0.06 |
| B: output-row projection | 36.6 mm (fails) | -0.015 | 0.06 |
| C: finger-midpoint + symmetric fingers | 53.6 mm | +0.334 | 0.06 |
| D: tilt removal only | 32.1 mm | +0.034 | 0.51 |
| Submitted (C+D+A) | 55.6 mm | +0.458 | 0.51 |

The submitted edit also moves holds by about +2 mm in both environments and leaves pre-contact actions unchanged (0.001).

The weakest link in my evidence is what happens after a tipped cube un-freezes. In run 60 the tilt-removed policy, when I moved the hand 15–30 mm up, commanded downward and sideways motion with the gripper still closing, which could be a hover rather than a recovery. I will map this with forward passes only: for three frozen cases, evaluate the edited policy on a grid of hand positions around the frozen pose (height and sideways shifts, cube fixed), with the gripper as recorded and with it open, and read off the commanded motion and gripper command. If the field leads up to a height where the gripper opens and then down toward the cube, recovery is plausible; if it converges on a closed hover, the tilt edit does little and I should say so.

```python
def move_hand_xyz(O, dxyz, iters=4):
    """hand moved by dxyz (m) with orientation kept; cube stays where it is."""
    O2 = O.copy(); Q = O[:, 10:17].copy()
    tgt = fk_b(Q); tgt[:, :3] += np.asarray(dxyz)[None, :]
    for _ in range(iters):
        cur = fk_b(Q); J = jac_b(Q); err = tgt - cur
        for k in range(len(Q)):
            dq, *_ = lstsq(J[k], err[k], rcond=None); Q[k] += dq
    new = fk_b(Q); base = fk_b(O[:, 10:17])
    cube = O[:, 0:3].copy()
    O2[:, 45:56] = O[:, 45:56] + (new - base)
    O2[:, 10:17] = Q; O2[:, 17:24] = np.cos(Q); O2[:, 24:31] = np.sin(Q)
    O2[:, 7:10] = cube - O2[:, 45:48]
    return O2

def field(Wx, O, dzs, dys, open_gripper=False, dx=0.0):
    print('      rows: hand height shift; columns: hand sideways (y) shift; entries: commanded velocity (x,y,z mm/step) and a7')
    print('      ' + ' ' * 9 + ''.join(f'{f"dy={int(dy*1000):+d}mm":>34s}' for dy in dys))
    for dz in dzs:
        line = f'      dz={int(dz*1000):+3d}mm '
        for dy in dys:
            Om = move_hand_xyz(O, (dx, dy, dz))
            if open_gripper: Om[:, 56] = 0.04; Om[:, 57] = -0.04
            Om[:, 31:45] = 0; Om[:, 58:60] = 0
            a = policy_act(Wx, Om); v = eef_vel(Om, a)
            line += f'   ({v[:,0].mean():+5.1f},{v[:,1].mean():+5.1f},{v[:,2].mean():+5.1f}) a7 {a[:,7].mean():+.2f}'
        print(line)

for env, i in (('train', 57), ('train', 89), ('target', 15)):
    O = (To if env == 'train' else Go)[i, 480:500]
    print(f'\n{env} ep{i}: frozen pose g2c (x,y,z) mm = ({O[:,7].mean()*1000:+.0f},{O[:,8].mean()*1000:+.0f},{O[:,9].mean()*1000:+.0f}), opening {opening(O).mean():.1f} mm  [g2c y = cube y - hand y; moving the hand by dy changes g2c y by -dy]')
    print('   edited policy, gripper as recorded (closed):')
    field(Wfinal, O, (0.0, 0.015, 0.030, 0.050), (-0.020, -0.010, 0.0, 0.010))
    print('   edited policy, gripper open:')
    field(Wfinal, O, (0.0, 0.015, 0.030, 0.050), (-0.020, -0.010, 0.0, 0.010), open_gripper=True)
```