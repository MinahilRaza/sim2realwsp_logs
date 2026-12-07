HYPOTHESIS: The target pot is larger (body half-size 0.084 m vs 0.07 m; rim and handle bars 2.8 cm higher, handles 1.4 cm farther from the centre), while the policy's approach is a saturated, feed-forward shoulder descent toward a grasp posture referenced to the training handle height, with the other joints steering by feedback; in the target the fingers therefore reach bar-top height about 10 steps early with the gripper still about 5 cm inside the handle bar, land on the rim or a bar and stay pressed there, and the absolute hold height leaves little lift clearance.

Subtracting a population direction from the shoulder output is too imprecise: with the grasp-referenced direction the modified shoulder command is negative in 33% of robot1's early-approach states and in 39-66% of robot0's states just before the grasp, because the saturation depth varies too much (robot1 pre-clip 1.0-3.3) for a subtraction to land on a fixed level. So I drop that route. The earlier evidence suggests a better one: the shoulder is feed-forward and cannot be influenced through what the network perceives, but the other joints are under feedback (horizontal closing rate tracks distance with correlation 0.8-0.9, and the elbow output is unsaturated). In my earlier stretch test the virtual displacement was expressed mostly as a shoulder offset (minimum-norm inverse kinematics), which the network cannot act on. If instead the perceived displacement is expressed only in the feedback joints, with the shoulder perceived truthfully, the network should physically raise and retract the gripper through elbow and wrist while the shoulder runs its usual course. I will test this with exact virtual observations in the predictor: the perceived gripper offset grows from zero at home to the full geometric shift (2.8 cm down, 1.4 cm inward) as the gripper approaches the handle, computed by inverse kinematics with the shoulder held fixed. If touchdown clearance on the 100 target starts rises to the training level, this is the mechanism to implement.

```python
def ik_shift_fixed(q, r, dp, fixed=(1,), iters=8):
    """joint config with eef displaced by dp (world), orientation kept, joints in `fixed` unchanged (6x6 solve when one joint fixed)"""
    q0 = q.copy(); p0, R0 = fk_eef(q0, r); qn = q0.copy()
    free = [j for j in range(7) if j not in fixed]
    for _ in range(iters):
        p, R = fk_eef(qn, r)
        ep = p0 + dp - p
        Rerr = np.einsum('...ij,...kj->...ik', R0, R)
        er = 0.5 * np.stack([Rerr[..., 2, 1] - Rerr[..., 1, 2], Rerr[..., 0, 2] - Rerr[..., 2, 0], Rerr[..., 1, 0] - Rerr[..., 0, 1]], -1)
        Jp, Jr = jac_pos(qn, r); J = np.concatenate([Jp, Jr], -2)[..., free]
        JJt = J @ np.swapaxes(J, -1, -2) + 1e-7 * np.eye(6)
        dq = np.einsum('...ji,...j->...i', J, np.linalg.solve(JJt, np.concatenate([ep, er], -1)[..., None])[..., 0])
        qn[..., free] = qn[..., free] + dq
    return qn

REL_HOME_TG = Z_HOME_REL_TG          # 0.0526: nominal target home height above handle site
def virt_progress(obs, z_ref=0.014, db=DB, fixed=(1,), radial_scaled=True, s_clip=None):
    """exact virtual observation: handles/pot as for a training pot; each gripper perceived displaced by -s*D_r with
    s = (REL_HOME - rel)/(REL_HOME - z_ref) (0 at home height, 1 at rel=z_ref), D_r = 2db*ez +- db*u; joints by IK with `fixed` joints unchanged"""
    o = obs.copy()
    h0 = obs[..., F['handle0_xpos']]; h1 = obs[..., F['handle1_xpos']]; c = obs[..., F['pot_pos']]
    u = (h0 - h1) / np.linalg.norm(h0 - h1, axis=-1, keepdims=True); ez = np.array([0, 0, 1.0])
    axis = ((h0 + h1) / 2 - c); axis = axis / np.linalg.norm(axis, axis=-1, keepdims=True)
    o[..., F['pot_pos']] = c + db * axis - 2 * db * ez
    Dr = {0: 2 * db * ez + db * u, 1: 2 * db * ez - db * u}
    for r in (0, 1):
        hv = obs[..., F[f'handle{r}_xpos']] - Dr[r]; o[..., F[f'handle{r}_xpos']] = hv
        rel = -obs[..., F[f'gripper{r}_to_handle{r}']][..., 2]
        s = (REL_HOME_TG - rel) / (REL_HOME_TG - z_ref)
        if s_clip is not None: s = np.clip(s, s_clip[0], s_clip[1])
        disp = -s[..., None] * Dr[r] if radial_scaled else -(s[..., None] * 2 * db * ez + (Dr[r] - 2 * db * ez))
        qn = ik_shift_fixed(obs[..., F[f'robot{r}_joint_pos']], r, disp, fixed=fixed) if fixed else ik_shift(obs[..., F[f'robot{r}_joint_pos']], r, disp)
        en = obs[..., F[f'robot{r}_eef_pos']] + disp
        o[..., F[f'robot{r}_joint_pos']] = qn; o[..., F[f'robot{r}_joint_pos_cos']] = np.cos(qn); o[..., F[f'robot{r}_joint_pos_sin']] = np.sin(qn)
        o[..., F[f'robot{r}_eef_pos']] = en; o[..., F[f'gripper{r}_to_handle{r}']] = hv - en
    return o

# sanity: IK with fixed shoulder
qt = obs_tr[:5, 20, F['robot0_joint_pos']]; qn = ik_shift_fixed(qt, 0, np.array([0, 0, -0.028]))
print('fixed-shoulder IK: eef shift', (fk_eef(qn, 0)[0] - fk_eef(qt, 0)[0])[0].round(4), ' dq', (qn - qt)[0].round(3), ' | min-norm dq', (ik_shift(qt, 0, np.array([0, 0, -0.028])) - qt)[0].round(3))
ov0 = virt_progress(init_T)
print('virtual target init vs train init: max |diff| in joints', np.abs(ov0[:, 19:26] - obs_tr[:, 0, 19:26]).max().round(3), ' g2h0', np.abs(ov0[:, 13:16] - obs_tr[:, 0, 13:16]).max().round(4), ' s at home 5/50/95:', np.percentile((REL_HOME_TG + init_T[:, 15]) / (REL_HOME_TG - 0.014), [5, 50, 95]).round(2))

print('\nprogress-indexed virtualisation, perceived offset in feedback joints only (shoulder truthful), exact, TARGET starts (100 seeds), b=0.084')
for zr in (0.014, 0.02):
    fn = lambda o, zr=zr: policy_act(W_orig, virt_progress(o, z_ref=zr))
    P_p, A_p = free_rollout(fn, init_T, 60); _ = td_summary(f'fixed-shoulder, z_ref {zr}', P_p, 0.084); path_summary(f'   path z_ref {zr}', P_p, ts=(0, 10, 20, 25, 30, 40))
fn = lambda o: policy_act(W_orig, virt_progress(o, z_ref=0.014, fixed=()))
P_q, _ = free_rollout(fn, init_T, 60); _ = td_summary('min-norm IK (shoulder included), z_ref 0.014', P_q, 0.084)
```