HYPOTHESIS: the cube is roughly three times heavier in the target environment; the policy's hold feedback is too weak to carry the extra weight (the arm sags and the cube sinks towards 0.84 m), and its marginal grasps (off-centre pinches, tilted jams) hold a light cube but lose a heavy one.

The last run refutes the "grip harder" idea: during holds the reconstructed gripper command stays at 0.8-1.0 almost all the time in both environments (mean 0.96, fraction at or below 0.6 essentially zero), and creep does not get worse when the command dips, so the gripper command is not the lever. It also quantifies creep: about 0.86 mm per 100 steps in the target against about 0.45 in the matched training episodes, a factor near 2 episode by episode (for example 0.62 to 1.27, 0.48 to 0.93, 0.35 to 0.82). That leaves the arm's lift and hold response as the place where the policy's own computation can be adapted to the weight. I will now map how the policy's hold actions depend on cube height: bin all held states by cube z and report the cycle-averaged lifting actions (joints 1, 3, 5) in each environment, plus the net vertical speed. If the mean lift action barely increases as the cube sinks from 0.87 to 0.84 m, the restoring gain is too small for the heavier load and should be strengthened; a strong increase near 0.84 would instead mean the policy already defends the threshold and the sag is harmless.

```python
def held_mask(O):
    d = np.linalg.norm(O[..., 7:10], axis=-1)
    op = O[..., 56] - O[..., 57]
    return (d < 0.03) & (op > 0.035) & (op < 0.06) & (O[..., 2] > 0.826)

def z_table(O, A, name):
    m = held_mask(O)
    m[:, :130] = False          # skip the initial lift transient
    m[:, -1] = False
    z = O[..., 2]
    dz = np.zeros_like(z); dz[:, :-1] = z[:, 1:] - z[:, :-1]
    dez = np.zeros_like(z); dez[:, :-1] = O[:, 1:, 47] - O[:, :-1, 47]
    print(f'\n{name}: held states after step 130, binned by cube z')
    print(' z bin (m)        |    n  | mean a1   a3      a5     | mean d(cube z) mm/step | mean d(eef z) mm/step | mean g2c z')
    edges = [0.826, 0.835, 0.840, 0.844, 0.848, 0.852, 0.856, 0.860, 0.864, 0.868, 0.872, 0.88]
    for lo, hi in zip(edges[:-1], edges[1:]):
        mm = m & (z >= lo) & (z < hi)
        if mm.sum() < 20: 
            print(f' [{lo:.3f},{hi:.3f}) | {mm.sum():5d} |'); continue
        a = A[mm]
        print(f' [{lo:.3f},{hi:.3f}) | {mm.sum():5d} | {a[:,1].mean():+.4f} {a[:,3].mean():+.4f} {a[:,5].mean():+.4f} | {dz[mm].mean()*1000:+.4f} | {dez[mm].mean()*1000:+.4f} | {O[mm][:, 9].mean():+.4f}')

z_table(To, Ta, 'TRAIN (100 eps)')
z_table(Go, Ga, 'TARGET (20 eps)')

# end-of-episode cube height distribution for episodes that hold at the end
zT = To[:, -1, 2][tr['success'].astype(bool)]; zG = Go[:, -1, 2][tg['success'].astype(bool)]
print('\nfinal cube z of successful episodes: train mean %.4f min %.4f, 10th pct %.4f | target mean %.4f min %.4f, 10th pct %.4f' % (zT.mean(), zT.min(), np.percentile(zT, 10), zG.mean(), zG.min(), np.percentile(zG, 10)))
# sink rate over the last 200 steps for episodes continuously held over that span
def sink(O):
    out = []
    for e in range(O.shape[0]):
        if (O[e, 300:, 2] > 0.84).all():
            out.append((O[e, 499, 2] - O[e, 300, 2]) * 1000)
    return np.array(out)
sT, sG = sink(To), sink(Go)
print('cube z change over steps 300-499 (mm), continuously held: train mean %+.2f (n=%d), target mean %+.2f (n=%d)' % (sT.mean(), len(sT), sG.mean(), len(sG)))
print(' matched first-20 train episodes mean %+.2f' % sink(To[:20]).mean())
```