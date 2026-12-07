HYPOTHESIS: The target environment adds delta(t) = constant world-frame offset b ≈ (+0.015, +0.015, 0) m plus white noise (3 mm/axis) to the observed carton position; the policy is steered mainly by milk_to_eef_pos, where the offset appears as R(t)^T·b (a function of hand orientation), so the hand is positioned ~2 cm off the real carton and the grasp fails or is delayed.

The "first close command" turned out to be a poor grasp marker (the gripper command goes positive by step ~6 in most episodes), so I will not use it. The useful result is the orientation range: the quaternion keeps a consistent sign (qx between 0.49 and 1.0, no flips), but the hand tilts up to ~64° and yaws over ~125° before the grasp, so R^T·b varies a lot and a constant correction for milk_to_eef_pos cannot be accurate. Since R^T·b is quadratic in the quaternion, a first layer that is linear in eef_quat can only approximate it; I need to know how good that approximation is over the orientations the policy actually visits. I will compare, on all clean training states with the offset applied synthetically: (a) no correction, (b) a constant gripper-frame correction, (c) an analytic first-order expansion of R(q)^T·b around a nominal quaternion, (d) the same using the unit-norm identity |q|²=1 to remove the leading second-order error, and (e) the exact correction, reporting both the residual offset in mm and the resulting action error relative to the original policy on clean observations.

```python
bx, by, bz = b_w
def RTb(q):
    """exact R(q)^T b for quaternions q (N,4) in x,y,z,w order"""
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R00 = 1 - 2 * (y*y + z*z); R01 = 2 * (x*y - z*w); R02 = 2 * (x*z + y*w)
    R10 = 2 * (x*y + z*w); R11 = 1 - 2 * (x*x + z*z); R12 = 2 * (y*z - x*w)
    R20 = 2 * (x*z - y*w); R21 = 2 * (y*z + x*w); R22 = 1 - 2 * (x*x + y*y)
    return np.stack([bx*R00 + by*R10 + bz*R20, bx*R01 + by*R11 + bz*R21, bx*R02 + by*R12 + bz*R22], 1)
qa = OT[:, :, eq].reshape(-1, 4)
print('check RTb vs scipy:', np.abs(RTb(qa) - bg.reshape(-1, 3)).max())

# quadratic forms: (R^T b)_k = q^T M_k q  (using |q|=1 to write the "1" as q^T q), order x,y,z,w
def quad_forms(b):
    bx, by, bz = b
    M = np.zeros((3, 4, 4))
    def sym(k, i, j, v): M[k, i, j] += v / 2; M[k, j, i] += v / 2
    X, Y, Z, Wq = 0, 1, 2, 3
    # R00=x2-y2-z2+w2, R11=-x2+y2-z2+w2, R22=-x2-y2+z2+w2
    for k, (i, v) in enumerate([(0, bx), (1, by), (2, bz)]):
        d = np.array([-1., -1., -1., 1.]); d[i] = 1.0
        M[k] += v * np.diag(d)
    sym(0, X, Y, 2*by); sym(0, Z, Wq, 2*by); sym(0, X, Z, 2*bz); sym(0, Y, Wq, -2*bz)   # R10, R20
    sym(1, X, Y, 2*bx); sym(1, Z, Wq, -2*bx); sym(1, Y, Z, 2*bz); sym(1, X, Wq, 2*bz)   # R01, R21
    sym(2, X, Z, 2*bx); sym(2, Y, Wq, 2*bx); sym(2, Y, Z, 2*by); sym(2, X, Wq, -2*by)   # R02, R12
    return M
Mq = quad_forms(b_w)
print('check quadratic form:', np.abs(np.einsum('ni,kij,nj->nk', qa, Mq, qa) - RTb(qa)).max())

def taylor(q0, lam=None):
    """affine approx  R(q)^T b ~ c + G q  from expansion of q^T (M_k + lam_k I) q - lam_k around q0"""
    G = np.zeros((3, 4)); c = np.zeros(3)
    for k in range(3):
        Mk = Mq[k] + (0 if lam is None else lam[k]) * np.eye(4)
        G[k] = 2 * q0 @ Mk
        c[k] = -(q0 @ Mk @ q0) - (0 if lam is None else lam[k])
    return c, G

flat = lambda m: m.reshape(-1)
grasped = PH[:, :, 1]
sets = {'all': np.ones(E*T, bool), 'pre-grasp': flat(pre), 'near pre-grasp': flat(near), 'grasped': flat(grasped)}
q0 = qa[flat(near) | flat(grasped)].mean(0); q0 /= np.linalg.norm(q0)
print('nominal q0 (mean hand orientation near/holding the carton):', q0)
# principal deviation direction of q around q0 (for the unit-norm trick)
dq = qa[flat(near) | flat(grasped)] - q0
ev, evec = np.linalg.eigh(dq.T @ dq / len(dq))
print('deviation covariance eigenvalues:', ev, '\nprincipal directions (cols):\n', evec)
v1, v2 = evec[:, -1], evec[:, -2]
lam = np.array([-(ev[-1]*(v1 @ Mq[k] @ v1) + ev[-2]*(v2 @ Mq[k] @ v2) + ev[-3]*(evec[:, -3] @ Mq[k] @ evec[:, -3])) / (ev[-1] + ev[-2] + ev[-3]) for k in range(3)])
print('lambda (cancels the variance-weighted second-order term):', lam)

exact = RTb(qa)
approx = {'(a) none': np.zeros_like(exact),
          '(b) constant': np.tile(exact[flat(near) | flat(grasped)].mean(0), (len(qa), 1)),
          '(c) taylor@q0': (lambda cg: cg[0] + qa @ cg[1].T)(taylor(q0)),
          '(d) taylor@q0 + unit-norm': (lambda cg: cg[0] + qa @ cg[1].T)(taylor(q0, lam))}
for nm, ap in approx.items():
    err = np.linalg.norm(exact - ap, axis=1) * 1000
    print(f'{nm:27s} residual offset mm  ' + '  '.join(f'{s}: mean {err[m].mean():5.2f} p95 {np.percentile(err[m],95):5.2f} max {err[m].max():5.2f}' for s, m in sets.items()))
```