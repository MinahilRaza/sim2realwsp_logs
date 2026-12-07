HYPOTHESIS: The target pot is larger (body half-size 0.084 m vs 0.07 m; rim and handles 2.8 cm higher, handles 1.4 cm farther out), and the policy's approach path and lift height are set mostly in absolute robot coordinates, so the open gripper's inner finger lands on the raised, wider rim and the arm pushes down on it without progress; the absolute hold height additionally leaves the pot bottom only about 12 cm up instead of 14.

The finger geometry confirms the collision: in target failures at step 40 the eef sits 0.7-1.4 cm above the rim top (local z 0.091-0.098 versus rim 0.084) with the inner finger at local y 0.07-0.10, i.e. directly over the wall (0.074-0.084), while in training the same pass at step 20 clears the smaller wall (0.06-0.07) by 1-3 cm. It also shows the grasp style varies with pot yaw (the finger axis ranges from along to across the handle bar), so a fix cannot rely on one fixed set point. To analyse what the network reads and to translate joint actions into intended gripper motion, I need the arm kinematics. I will build a Panda forward-kinematics model from the standard DH parameters I remember (an assumption), fit only the base position and tool offset to the recorded joint angles and eef positions, and check the residual against the data; a sub-millimetre residual validates it, otherwise I will fall back to a regression Jacobian.

```python
def panda_fk(q):
    """q [...,7] -> list of (R_i, p_i) frames 1..7 in base frame (modified DH, remembered Franka parameters)"""
    a = [0, 0, 0, 0.0825, -0.0825, 0, 0.088]
    d = [0.333, 0, 0.316, 0, 0.384, 0, 0]
    al = [0, -np.pi/2, np.pi/2, np.pi/2, -np.pi/2, np.pi/2, np.pi/2]
    shp = q.shape[:-1]
    R = np.broadcast_to(np.eye(3), shp + (3, 3)).copy(); p = np.zeros(shp + (3,))
    frames = []
    for i in range(7):
        ca, sa = np.cos(al[i]), np.sin(al[i]); ct, st = np.cos(q[..., i]), np.sin(q[..., i])
        Rx = np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]])
        Rz = np.zeros(shp + (3, 3)); Rz[..., 0, 0] = ct; Rz[..., 0, 1] = -st; Rz[..., 1, 0] = st; Rz[..., 1, 1] = ct; Rz[..., 2, 2] = 1
        # T = Rotx(al) Transx(a) Rotz(th) Transz(d)
        p = p + R @ (Rx @ np.array([a[i], 0, 0]))            # Rx*[a,0,0] = [a,0,0]
        R = R @ Rx @ Rz
        p = p + R[..., :, 2] * d[i]
        frames.append((R.copy(), p.copy()))
    return frames

def rotz(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg)); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

KIN = {}
rng = np.random.default_rng(0)
for r, base_deg in ((0, 90), (1, -90)):
    q = allobs[..., F[f'robot{r}_joint_pos']].reshape(-1, 7); e = allobs[..., F[f'robot{r}_eef_pos']].reshape(-1, 3)
    sel = rng.choice(len(q), 20000, replace=False)
    R7, p7 = panda_fk(q[sel])[-1]
    best = None
    for bd in (base_deg, -base_deg, 0, 180):
        B = rotz(bd)
        # e = B p7 + B R7 t + bp  -> unknowns t (3), bp (3)
        A = np.concatenate([np.einsum('ij,njk->nik', B, R7), np.broadcast_to(np.eye(3), (len(sel), 3, 3))], axis=2).reshape(-1, 6)
        y = (e[sel] - p7 @ B.T).reshape(-1)
        sol, *_ = np.linalg.lstsq(A, y, rcond=None)
        res = (A @ sol - y).reshape(-1, 3)
        rms = np.sqrt((res**2).sum(1).mean())
        if best is None or rms < best[0]: best = (rms, bd, sol, np.abs(res).max())
    rms, bd, sol, mx = best
    KIN[r] = dict(B=rotz(bd), t=sol[:3], bp=sol[3:])
    print(f'robot{r}: base yaw {bd} deg, tool offset t = {sol[:3]}, base pos = {sol[3:]}, rms residual = {rms*1000:.3f} mm, max {mx*1000:.3f} mm')

def fk_eef(q, r):
    R7, p7 = panda_fk(q)[-1]; K = KIN[r]
    return (p7 + np.einsum('...ij,j->...i', R7, K['t'])) @ K['B'].T + K['bp'], np.einsum('ij,...jk->...ik', K['B'], R7)

def jac_pos(q, r):
    """position Jacobian [...,3,7] of the grip site and rotational Jacobian [...,3,7] (world frame)"""
    frames = panda_fk(q); K = KIN[r]
    R7, p7 = frames[-1]; pe = p7 + np.einsum('...ij,j->...i', R7, K['t'])
    Jp = np.zeros(q.shape[:-1] + (3, 7)); Jr = np.zeros(q.shape[:-1] + (3, 7))
    for i, (Ri, pi) in enumerate(frames):
        z = Ri[..., :, 2]
        Jp[..., :, i] = np.cross(z, pe - pi); Jr[..., :, i] = z
    return np.einsum('ij,...jk->...ik', K['B'], Jp), np.einsum('ij,...jk->...ik', K['B'], Jr)

# validation: finite-difference check of jacobian against recorded eef displacement over single steps
for r in (0, 1):
    q = obs_tr[:, :, F[f'robot{r}_joint_pos']]; e = obs_tr[:, :, F[f'robot{r}_eef_pos']]
    Jp, Jr = jac_pos(q[:, :-1], r)
    pred = np.einsum('...ij,...j->...i', Jp, q[:, 1:] - q[:, :-1]); true = e[:, 1:] - e[:, :-1]
    print(f'robot{r}: jacobian one-step prediction rms err {np.sqrt(((pred-true)**2).sum(-1).mean())*1000:.4f} mm vs rms motion {np.sqrt((true**2).sum(-1).mean())*1000:.3f} mm')
    # eef orientation check: world z-axis of frame 7 vs approach axis from eef_quat
    _, R7w = fk_eef(q[:5, ::50], r); Re = eef_R(obs_tr[:5, ::50], r)
    Rt = np.einsum('...ji,...jk->...ik', R7w, Re)   # tool rotation should be constant
    print('   tool rotation (R7^T Re) mean:\n', Rt.reshape(-1, 3, 3).mean(0), '\n   std max', Rt.reshape(-1, 3, 3).std(0).max())
```