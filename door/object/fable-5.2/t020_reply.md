HYPOTHESIS: The target handle lever is about 70% of the training size (about 45 mm shorter, tip 20 mm before the handle site) while handle_pos is unchanged, so the policy's palm lands beyond the lever tip, catches only its end, and slides off before the latch releases.

Run 19 shows that an input-side virtual shift does move the placement attractor, and by roughly the intended amount. With an exact 45 mm shift, the handle-inputs version (T1) moves the along-lever attractor by -43 mm in the approach, -33 mm in the turn and -48 mm in the pull phase. The "virtual hand" version (T2) gives -45, -39 and -62 mm. The residual command error at the displaced position falls from 24-38 mm/step (no edit) to 12-19 mm/step, but not to zero, and the gripper action remains quite different. With T2 all Cartesian inputs are restored exactly, so the remaining sensitivity must come through the joint-angle inputs, which also encode hand position (several joints have sigmas of only 0.02-0.05 rad). The consistent version of the idea therefore also shifts the perceived joint angles by the average arm Jacobian's inverse (T6), which is still a linear input edit. I will compute that average inverse Jacobian and its variability over the operating region, then compare T1, T2 and T6 by the full 3D attractor shift (lever, normal, up) and residual error per phase.

```python
# average min-norm inverse Jacobian (joint change per metre of hand translation, no rotation) over the operating region near the handle
near = (d_all < 0.10)
sel = sample_phase(near, n=4000, seed=1); On = obs_tr[sel[:, 0], sel[:, 1]]
J6n, _, _ = jac6(On[:, 14:21])
Bn = np.linalg.pinv(J6n)[:, :, :3]                      # [N,7,3]
JBAR = Bn.mean(0)
print('mean inverse Jacobian (7x3, rad per m):\n', JBAR, '\nstd over states:\n', Bn.std(0))
print('relative variability ||std||/||mean|| =', np.linalg.norm(Bn.std(0)) / np.linalg.norm(JBAR))
QBAR = On[:, 14:21].mean(0); print('mean joint config near handle', QBAR)
# how well does the constant inverse reproduce a 45 mm displacement? position error of FK(q + JBAR d) - (p + d)
for dvec in ([0.045, 0, 0], [0, 0.045, 0], [0, 0, 0.045]):
    d_ = np.tile(dvec, (len(On), 1)); q2 = On[:, 14:21] + d_ @ JBAR.T
    e = fk_full(q2)[0] - (On[:, 49:52] + d_)
    print('disp', dvec, 'FK position error rms (mm)', 1000 * np.sqrt((e ** 2).sum(1).mean()))

def inject_T6(O, delta, kq=1.0):
    # fully consistent "virtual hand displaced by -delta": relative vectors, eef_pos and (linearised) joint angles
    O2 = O.copy()
    O2[:, 10:13] += delta; O2[:, 7:10] += delta; O2[:, 49:52] -= delta
    dq = -kq * delta @ JBAR.T
    O2[:, 14:21] += dq
    O2[:, 21:28] += -np.sin(QBAR) * dq           # d cos = -sin(qbar) dq  (constant-coefficient linearisation)
    O2[:, 28:35] += np.cos(QBAR) * dq            # d sin =  cos(qbar) dq
    return O2

def attractor3d(inject_fn, O, l, nn, up, shift=SHIFT, iters=3):
    # find mean 3D displacement s (lever, normal, up coords) at which edited policy's mean Cartesian command equals original's mean command
    B = np.stack([l, nn, up], -1)                              # world <- local columns
    tw0, a0 = twist_of(O, O); v0 = np.einsum('nij,ni->nj', B, tw0[:, :3])
    s = np.array([-shift, 0.0, 0.0])
    delta = -shift * l
    def vmean(sv):
        Oc = cf_obs(O, B @ sv)
        tw, a = twist_of(inject_fn(Oc, delta), Oc)
        return (np.einsum('nij,ni->nj', B, tw[:, :3]) - v0).mean(0), tw, a
    for _ in range(iters):
        f0, _, _ = vmean(s); K = np.zeros((3, 3)); h = 0.005
        for k in range(3):
            e = np.zeros(3); e[k] = h
            K[:, k] = (vmean(s + e)[0] - vmean(s - e)[0]) / (2 * h)
        s = s - np.linalg.solve(K, f0)
    f, tw, a = vmean(s)
    Oc = cf_obs(O, B @ s)
    res = np.sqrt(((np.einsum('nij,ni->nj', B, tw[:, :3]) - v0) ** 2).sum(1).mean()) * 1000
    return s, res, np.abs(a[:, 7] - a0[:, 7]).mean(), K
cands = {'T1 HP+H2E': lambda O, d: apply_inject(O, d, 'T1 HP+H2E'),
         'T2 H2E+D2E-EEF': lambda O, d: apply_inject(O, d, 'T2 H2E+D2E-EEF'),
         'T6 T2+joints(lin)': lambda O, d: inject_T6(O, d)}
for pname, mask in phases.items():
    sel = sample_phase(mask, n=800); O = obs_tr[sel[:, 0], sel[:, 1]]
    l = LEV[sel[:, 0], sel[:, 1]]; nn = NRM[sel[:, 0], sel[:, 1]]; up = np.cross(l, nn)
    print(f'\n=== {pname}')
    for cn, fn in cands.items():
        s, res, eg, K = attractor3d(fn, O, l, nn, up)
        print(f'  {cn:20s} attractor shift (lever, normal, up) = {np.round(s*1000,1)} mm ; residual cmd rms {res:5.1f} mm/step ; |d a7| {eg:.2f}')
```