HYPOTHESIS: The target pot is larger (body half-size 0.084 m vs 0.07 m; rim and handle bars 2.8 cm higher, handles 1.4 cm farther from the centre), while the policy's approach is a saturated, feed-forward shoulder descent with the other joints steering by feedback, all referenced to the training handle height; in the target the fingers reach bar-top height about 10 steps early with the gripper still about 5 cm inside the handle bar, land on the rim or a bar and stay pressed there, and the absolute hold height leaves little lift clearance.

The last test was invalid, not informative: with the shoulder fixed and the orientation also held, the inverse kinematics is singular (joint changes of 12-25 rad), because only two pitch joints remain for three planar quantities, so the virtual observations were garbage. The idea itself is still open and can be tested properly by giving up exact orientation: express the perceived gripper offset (2.8 cm down, 1.4 cm toward the pot centre) through base rotation, elbow and wrist only, matching position exactly and letting the perceived gripper pitch change slightly, with the shoulder perceived truthfully. If the network steers elbow and wrist by feedback, it will remove this perceived offset within the approach, which physically moves the real gripper 2.8 cm higher and 1.4 cm outward along the whole path while the shoulder makes its normal full-length descent, so touchdown timing is restored. I will implement this position-only inverse kinematics, check the size of the joint offsets and the pitch difference it implies, and run it in the predictor on the 100 target starts as a constant shift; the minimum-norm shift tested earlier (22% and 44% clean touchdowns) is the comparison.

```python
def ik_pos_joints(q, r, dp, joints=(0, 3, 5), iters=10):
    """joint config whose eef POSITION is displaced by dp, using only the listed joints (3x3 solve); orientation is free"""
    p0, _ = fk_eef(q, r); qn = q.copy(); jl = list(joints)
    for _ in range(iters):
        p, _ = fk_eef(qn, r); ep = p0 + dp - p
        Jp, _ = jac_pos(qn, r); J = Jp[..., jl]
        dq = np.linalg.solve(J + 1e-9 * np.eye(3), ep[..., None])[..., 0]
        qn[..., jl] = qn[..., jl] + dq
    return qn

def rebuild_robot_fields(o, r, qn, ref_quat):
    p, R7w = fk_eef(qn, r); Re = R7w @ Rtool
    qe = mat_to_quat(Re); sgn = np.sign((qe * ref_quat).sum(-1, keepdims=True)); sgn[sgn == 0] = 1; qe = qe * sgn
    qs = mat_to_quat(Re @ Rsite); qs = qs * np.where(qs[..., 3:4] < 0, -1.0, 1.0)
    o[..., F[f'robot{r}_joint_pos']] = qn; o[..., F[f'robot{r}_joint_pos_cos']] = np.cos(qn); o[..., F[f'robot{r}_joint_pos_sin']] = np.sin(qn)
    o[..., F[f'robot{r}_eef_pos']] = p; o[..., F[f'robot{r}_eef_quat']] = qe; o[..., F[f'robot{r}_eef_quat_site']] = qs
    return p

def virt_shift_fb(obs, db=DB, joints=(0, 3, 5)):
    """constant-shift virtual observation (handles and grippers shifted by -D_r) with the gripper offset expressed in `joints` only (shoulder truthful)"""
    o = obs.copy()
    h0 = obs[..., F['handle0_xpos']]; h1 = obs[..., F['handle1_xpos']]; c = obs[..., F['pot_pos']]
    u = (h0 - h1) / np.linalg.norm(h0 - h1, axis=-1, keepdims=True); ez = np.array([0, 0, 1.0])
    axis = ((h0 + h1) / 2 - c); axis = axis / np.linalg.norm(axis, axis=-1, keepdims=True)
    o[..., F['pot_pos']] = c + db * axis - 2 * db * ez
    Dr = {0: 2 * db * ez + db * u, 1: 2 * db * ez - db * u}
    for r in (0, 1):
        hv = obs[..., F[f'handle{r}_xpos']] - Dr[r]; o[..., F[f'handle{r}_xpos']] = hv
        qn = ik_pos_joints(obs[..., F[f'robot{r}_joint_pos']].astype(float), r, -Dr[r], joints=joints)
        p = rebuild_robot_fields(o, r, qn, obs[..., F[f'robot{r}_eef_quat']])
        o[..., F[f'gripper{r}_to_handle{r}']] = hv - p
    return o

ovf = virt_shift_fb(obs_tg[:, ::25])
for r in (0, 1):
    dq = ovf[..., F[f'robot{r}_joint_pos']] - obs_tg[:, ::25, F[f'robot{r}_joint_pos']]
    Rv = eef_R(ovf, r); Rr = eef_R(obs_tg[:, ::25], r)
    ang = np.degrees(np.arccos(np.clip((np.einsum('...ij,...ij->...', Rv, Rr) - 1) / 2, -1, 1)))
    perr = np.abs(ovf[..., F[f'robot{r}_eef_pos']] - (obs_tg[:, ::25, F[f'robot{r}_eef_pos']] - (np.array([0, 0, 2 * DB]) + (1 if r == 0 else -1) * DB * ((obs_tg[:, ::25, 7:10] - obs_tg[:, ::25, 10:13]) / 0.338)))).max()
    print(f'robot{r}: joint offsets (virtual - real) mean {dq.reshape(-1, 7).mean(0).round(3)} std {dq.reshape(-1, 7).std(0).round(3)}; orientation difference deg mean {ang.mean():.1f} max {ang.max():.1f}; position error {perr:.5f}')

print('\nconstant virtual shift expressed in base rotation/elbow/wrist (shoulder truthful), exact, TARGET starts (100 seeds), b=0.084')
fb_fn = lambda o: policy_act(W_orig, virt_shift_fb(o))
P_f, A_f = free_rollout(fb_fn, init_T, 60); res_f = td_summary('shift via joints 0,3,5', P_f, 0.084); path_summary('   path', P_f, ts=(0, 5, 10, 15, 20, 25, 30, 40))
fb2_fn = lambda o: policy_act(W_orig, virt_shift_fb(o, joints=(0, 3, 4)))
```