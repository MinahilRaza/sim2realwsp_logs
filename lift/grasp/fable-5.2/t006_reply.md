HYPOTHESIS: the cube is harder to hold in the target environment (heavier cube or weaker/slipperier finger grip): after grasping, the cube creeps downward between the fingers and the arm/gripper behave differently under load, so grasps that are marginal in training (fingertip or diagonal grasps) no longer lift the cube above 0.84 m.

The last run showed two things. In episode 6 the target fingers closed while the grip site was still 1.1 cm above the cube centre (training descended to 0.8 cm below it), and afterwards the policy kept commanding joint 1 downward (+0.3 to +0.8) without the gripper moving, so the cube is pinched by the fingertips and jammed against the table rather than lifted. In episode 1 (success in both) the target fingers stop slightly wider (0.0429 vs 0.0422 m), the cube drifts down relative to the gripper during the hold (-0.0157 to -0.0171 m, flat in training), and the target actions settle into steady non-zero values (a1 about +0.55, a5 about -0.43, a7 = +1) instead of the noisy near-zero-mean pattern in training. Steady non-zero arm actions with a nearly stationary gripper need explaining, so I will now look at joint positions and velocities during the hold in both environments, and quantify across all both-success episodes the downward creep of the cube in the grip, the finger opening at grasp and the per-joint drift. Consistent creep and joint drift in the target but not in training would confirm a load/grip change; no systematic difference would refute it.

```python
e = 1
print('ep 1: joint positions (q1,q3,q5), joint vel, actions over the hold')
print(' step | q1 tr/tg       | q3 tr/tg         | q5 tr/tg       | eefz tr/tg     | cubez tr/tg    | g2c z tr/tg')
for s in list(range(100, 500, 25)) + [499]:
    a, b = To[e, s], Go[e, s]
    print(f' {s:4d} | {a[11]:.4f} {b[11]:.4f} | {a[13]:.4f} {b[13]:.4f} | {a[15]:.4f} {b[15]:.4f} | {a[47]:.4f} {b[47]:.4f} | {a[2]:.4f} {b[2]:.4f} | {a[9]:+.4f} {b[9]:+.4f}')

# mean actions per window over the hold, ep 1
for lo, hi in [(140, 200), (200, 300), (300, 400), (400, 500)]:
    print(f'steps {lo}-{hi} mean arm+grip action train :', Ta[e, lo:hi].mean(axis=0))
    print(f'steps {lo}-{hi} mean arm+grip action target:', Ga[e, lo:hi].mean(axis=0))
    print(f'           mean joint vel train :', To[e, lo:hi, 31:38].mean(axis=0))
    print(f'           mean joint vel target:', Go[e, lo:hi, 31:38].mean(axis=0))

# creep of cube relative to gripper during hold, across both-success episodes
print('\n ep | g2c z at 150 -> 499 train | target | grip opening at 150 -> 499 train | target | cube z 150->499 train | target')
for e in both:
    a, b = To[e], Go[e]
    print(f' {e:2d} | {a[150,9]:+.4f} -> {a[499,9]:+.4f} | {b[150,9]:+.4f} -> {b[499,9]:+.4f} | {a[150,56]-a[150,57]:.4f} -> {a[499,56]-a[499,57]:.4f} | {b[150,56]-b[150,57]:.4f} -> {b[499,56]-b[499,57]:.4f} | {a[150,2]:.4f} -> {a[499,2]:.4f} | {b[150,2]:.4f} -> {b[499,2]:.4f}')
```