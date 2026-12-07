HYPOTHESIS: The target pot is larger (body half-size 0.084 m vs 0.07 m; rim and handle bars 2.8 cm higher, handles 1.4 cm farther from the centre), while the policy's approach is a saturated, feed-forward shoulder descent with the other joints steering by feedback, all referenced to the training handle height; in the target the fingers reach bar-top height about 10 steps early with the gripper still about 5 cm inside the handle bar, land on the rim or a bar and stay pressed there, and the absolute hold height leaves little lift clearance.

That test is again invalid for a numerical reason: the position-only inverse kinematics diverged (joint offsets of hundreds of radians, position error over a metre), so the virtual observations were meaningless and the predicted touchdown numbers from it must be ignored. Before running anything else through the predictor I need to find out why a three-joint position solve fails: either the 3x3 Jacobian of base rotation, elbow and wrist is badly conditioned at these postures or there is a bug in the iteration. I will inspect that Jacobian and its condition number at typical approach and grasp postures, look at which joint combinations give a well-conditioned position solve without the shoulder, and verify a damped solver on a handful of states (joint offsets, position error and implied orientation change) before using it.

```python
qs_test = np.concatenate([obs_tr[:3, 0, F['robot0_joint_pos']], obs_tr[:3, 25, F['robot0_joint_pos']], obs_tr[:3, 300, F['robot0_joint_pos']]]).astype(float)
Jp, Jr = jac_pos(qs_test, 0)
print('q (home, t=25, hold):\n', qs_test[[0, 3, 6]].round(3))
print('position Jacobian at t=25 state (rows x,y,z; cols joints 0..6):\n', Jp[3].round(3))
for js in ((0, 3, 5), (0, 3, 4), (2, 3, 5), (0, 2, 3), (3, 5), (0, 3, 5, 6), (0, 2, 3, 4, 5, 6)):
    Jsub = Jp[..., list(js)]
    sv = np.linalg.svd(Jsub, compute_uv=False)
    print(f'joints {js}: singular values at home {sv[0].round(3)}, t=25 {sv[3].round(3)}, hold {sv[6].round(3)}')

def ik_pos_dls(q, r, dp, joints, iters=15, damp=1e-4):
    """damped least-squares position-only IK restricted to `joints` (minimum-norm in those joints)"""
    p0, _ = fk_eef(q, r); qn = q.astype(float).copy(); jl = list(joints)
    for _ in range(iters):
        p, _ = fk_eef(qn, r); ep = p0 + dp - p
        Jp, _ = jac_pos(qn, r); J = Jp[..., jl]
        A = J @ np.swapaxes(J, -1, -2) + damp * np.eye(3)
        dq = np.einsum('...ji,...j->...i', J, np.linalg.solve(A, ep[..., None])[..., 0])
        qn[..., jl] += dq
    return qn
for js in ((0, 3, 5), (0, 2, 3, 4, 5, 6)):
    qn = ik_pos_dls(qs_test, 0, np.array([0.0, 0.014, -0.028]), js)
    pe = fk_eef(qn, 0)[0] - fk_eef(qs_test, 0)[0]
    Rv = fk_eef(qn, 0)[1]; Rr = fk_eef(qs_test, 0)[1]
    ang = np.degrees(np.arccos(np.clip((np.einsum('...ij,...ij->...', Rv, Rr) - 1) / 2, -1, 1)))
    print(f'DLS joints {js}: achieved shift {pe[[0, 3, 6]].round(4).tolist()}; dq at t=25 {(qn - qs_test)[3].round(3)}; orientation change deg {ang[[0, 3, 6]].round(1)}')
```