HYPOTHESIS: The target carton is a scaled-down carton (body origin rests 1.9 cm lower, top about 3.8 cm lower, narrower); the policy brings the hand to the contact height it learned for the tall carton (grip site about 5.6 cm above the carton origin, hand z about 0.937 m), which is the top edge of the short carton; target grasps only succeed when the hand is 2.8-3.9 cm above the origin at first contact, so the hand needs to be about 2 cm lower relative to the origin (about 4 cm lower in absolute height) when it closes.

Training contacts happen with the hand 5.6 ± 1.0 cm above the carton origin (5-95%: 4.2-7.4 cm); target failures made contact at 4.4-5.8 cm, target successes at 2.8-3.9 cm, so the trained contact height is exactly the failing range on the short carton. Now I will build the counterfactual tool from the verified kinematics: displace the hand vertically (orientation fixed) in recorded pre-contact observations, recompute all dependent inputs consistently (joint_pos, cos, sin, eef_pos, relative position), and read out the gripper command and the commanded vertical hand motion as a function of the true hand height. This gives the policy's "closing height" and "descent stop height" in each environment and will later be the offline test for any edit.

```python
def fk_site(q):
    R7, p7 = fk_flange(q)
    return R7, base_off + p7 + R7 @ tool_off
def jac(q, eps=1e-5):
    """numeric Jacobian (N,6,7): position (world) and rotation-vector (world) of the site."""
    q = np.atleast_2d(q); N = q.shape[0]
    R0, p0 = fk_site(q)
    J = np.zeros((N, 6, 7))
    for j in range(7):
        dq = q.copy(); dq[:, j] += eps
        R1, p1 = fk_site(dq)
        J[:, :3, j] = (p1 - p0) / eps
        dR = np.einsum('nij,nkj->nik', R1, R0)  # R1 R0^T
        J[:, 3:, j] = np.stack([dR[:, 2, 1] - dR[:, 1, 2], dR[:, 0, 2] - dR[:, 2, 0], dR[:, 1, 0] - dR[:, 0, 1]], 1) / (2 * eps)
    return J
def displace(obs, d, iters=6):
    """Return observations with the hand displaced by world vector d (N,3) or (3,), orientation fixed. Updates joint_pos/cos/sin, eef_pos, milk_to_eef_pos."""
    o = np.array(obs, dtype=np.float64, copy=True)
    q = o[:, 14:21].copy()
    R0, p0 = fk_site(q)
    tgt = p0 + d
    for _ in range(iters):
        R, p = fk_site(q)
        dR = np.einsum('nij,nkj->nik', R0, R)
        w = np.stack([dR[:, 2, 1] - dR[:, 1, 2], dR[:, 0, 2] - dR[:, 2, 0], dR[:, 1, 0] - dR[:, 0, 1]], 1) / 2
        e = np.concatenate([tgt - p, w], 1)
        J = jac(q)
        dq = np.einsum('nij,nj->ni', np.linalg.pinv(J), e)
        q = q + dq
    R, p = fk_site(q)
    dq_tot = q - o[:, 14:21]
    o[:, 14:21] = q; o[:, 21:28] = np.cos(q); o[:, 28:35] = np.sin(q)
    o[:, 49:52] = o[:, 49:52] + (p - p0)
    # relative position: R_eef^T (milk - eef); orientation unchanged so rel changes by -R^T d_actual
    Re = Rot.from_quat(o[:, 52:56])
    o[:, 0:3] = o[:, 0:3] - Re.inv().apply(p - p0)
    return o, dq_tot, np.abs(p - tgt).max()
# test tool
X = obs_tr[:10, 60].copy()
X2, dq, err = displace(X, np.array([0, 0, -0.038]))
print('IK residual', err, 'mean dq for -3.8 cm:', dq.mean(0).round(4), 'std', dq.std(0).round(4))
print('eef z before/after', X[:3, 51], X2[:3, 51], 'rel before/after', X[:3, 0:3], X2[:3, 0:3])
def cart_cmd(obs, a):
    J = jac(obs[:, 14:21])
    return np.einsum('nij,nj->ni', J[:, :3], 0.05 * np.clip(a[:, :7], -1, 1))
# sanity: commanded cartesian motion vs actual next-step motion on training data
Xs = obs_tr[:20, 30:120].reshape(-1, 64); As = act_tr[:20, 30:120].reshape(-1, 8)
cm = cart_cmd(Xs, As); actual = (obs_tr[:20, 31:121, 49:52] - obs_tr[:20, 30:120, 49:52]).reshape(-1, 3)
for k in range(3):
    print('axis', k, 'corr(cmd, actual next-step motion)', np.corrcoef(cm[:, k], actual[:, k])[0, 1].round(3), 'slope', (cm[:, k] @ actual[:, k] / (cm[:, k] @ cm[:, k])).round(3))
```