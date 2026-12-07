HYPOTHESIS: the cube is heavier in the target environment (possibly about three times: the vertical hold effort implied by the mean hold actions is 0.058 in the target against 0.020 in training, in Jacobian-weighted action units), which loads the arm in holds and stops sloppy grasps from self-correcting.

The kinematic model fitted from data is accurate to about 0.05 mm on held-out states, so I can build counterfactual states: the same grasp, with the hand and cube moved up or down together. I will now compute the policy's vertical drive (the gripper-height Jacobian row times the arm action) as a function of a height shift for four groups: training holds, target holds, the episode 6 stall, and the episode 16 and 18 jams. If the hypothesis is right, the drive should fall with height and cross the training load level (about 0.020) near the training hold height, and cross the target level (about 0.058) lower, near the observed target hold height. For the stall and jam states it should show whether there is any nearby height at which the policy would deliver enough lift. I will also estimate the training cube's own load with a hold indicator in the response model, to get the mass ratio more directly.

```python
def fk_b(Q): return kin.predict(poly.transform(Q))
def jac_b(Q, eps=1e-4):
    n = len(Q); J = np.zeros((n, 11, 7))
    for j in range(7):
        d = np.zeros(7); d[j] = eps
        J[:, :, j] = (fk_b(Q + d) - fk_b(Q - d)) / (2 * eps)
    return J

def shift_states(O, dz, iters=4):
    """same grasp, hand+cube moved vertically by dz (m). O [n,60]. Returns new obs and achieved position error."""
    O = O.copy(); Q = O[:, 10:17].copy()
    tgt = fk_b(Q); tgt[:, 2] += dz
    for _ in range(iters):
        cur = fk_b(Q); J = jac_b(Q)
        err = tgt - cur
        for k in range(len(Q)):
            dq, *_ = lstsq(J[k], err[k], rcond=None)
            Q[k] += dq
    new = fk_b(Q)
    # apply the *change* predicted by the kinematic model to the recorded values (keeps the small model offset out)
    base = fk_b(O[:, 10:17])
    g2c = O[:, 7:10].copy()
    O[:, 45:56] = O[:, 45:56] + (new - base)
    O[:, 10:17] = Q; O[:, 17:24] = np.cos(Q); O[:, 24:31] = np.sin(Q)
    O[:, 0:3] = O[:, 45:48] + g2c
    return O, np.abs(new[:, :3] - tgt[:, :3]).max()

def vdrive(W, O):
    a = policy_act(W, O)
    Jz = jac_b(O[:, 10:17])[:, 2, :]
    return (Jz * a[:, :7]).sum(1), a

W = current_weights()
rs = np.random.RandomState(1)
def sample(mask, O, n):
    idx = np.argwhere(mask); sel = idx[rs.choice(len(idx), min(n, len(idx)), replace=False)]
    return O[sel[:, 0], sel[:, 1]]
groups = {}
groups['train hold'] = sample(mtr, To, 300)
groups['target hold'] = sample(mtg, Go, 300)
groups['ep6 stall'] = Go[6, 130:499:3]
groups['ep16 jam'] = Go[16, 110:400:3]
groups['ep18 jam'] = Go[18, 110:390:3]
shifts = [-30, -20, -10, -5, 0, 5, 10, 20]
print('check: v at shift 0 equals recorded-state value; mean cube z of group; mean vertical drive Jz.a (m/rad*action units) at each height shift (mm)')
print(f'{"group":14s} {"cube z":>7s} ' + ' '.join(f'{s:+7d}' for s in shifts))
curves = {}
for nm, O in groups.items():
    row = []
    for s in shifts:
        Os, e = shift_states(O, s / 1000)
        v, a = vdrive(W, Os)
        row.append(v.mean())
    curves[nm] = np.array(row)
    print(f'{nm:14s} {(O[:,2].mean()-0.8)*1000:7.1f} ' + ' '.join(f'{x:+7.3f}' for x in row))
print('max position error of shift (mm):', e * 1000)

# load of the TRAIN cube: response model on train data with a hold indicator (free = cube untouched on table, gripper far above or open)
free_mask = np.zeros((100, 499), bool)
for i in range(100):
    cz = To[i, :, 2] - 0.8
    untouched = (cz < 0.0225) & (To[i, :, 9] < -0.03)       # cube resting, gripper > 3 cm above the cube centre
    free_mask[i] = untouched[:-1] & untouched[1:]
Xf2, Yf2 = collect(To, Ta, free_mask); Xh2, Yh2 = collect(To, Ta, mtr)
Xall = np.concatenate([np.c_[Xf2, np.zeros(len(Xf2))], np.c_[Xh2, np.ones(len(Xh2))]])
Yall = np.concatenate([Yf2, Yh2])
Bi, *_ = lstsq(Xall, Yall, rcond=None)
print('n free', len(Xf2), 'n hold', len(Xh2))
print('train-cube load (hold indicator, mrad/step):', (Bi[-1] * 1000).round(4))
print('extra target load (mrad/step)             :', (rb.mean(0) * 1000).round(4))
ratio = (Bi[-1] + rb.mean(0)) / Bi[-1]
print('implied (target load)/(train load) per joint:', ratio.round(2))
```