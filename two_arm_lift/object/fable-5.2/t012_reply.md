HYPOTHESIS: The target pot is larger (body half-size 0.084 m vs 0.07 m; rim and handles 2.8 cm higher, handles 1.4 cm farther from the centre), while the policy's descent, gripper-closing and hold heights are referenced mostly to its own joint angles, so the open gripper comes down on the raised, wider rim and stalls there, and lifts end with too little clearance.

The joint response in free space is a clean linear recurrence: the fitted coefficients (about 0.050 and 0.034 for the position step, 0.45 and 1.7 for the velocity) agree with the analytic critically damped kp = 50 controller, with residuals below 0.0004 rad per step against typical steps of 0.004-0.007 rad. That is good enough to predict the contact-free approach path under a modified policy. I will now assemble a free-space predictor (joint recurrence plus the validated forward kinematics to rebuild every observation field, with the pot held still), and validate it by replaying the original policy from the recorded initial states of training and target episodes and comparing predicted with recorded gripper paths over the first 20-25 steps. I first need to check how the two eef quaternion fields relate to the kinematic model so the rebuilt observations match the recorded ones. If the open-loop prediction error stays within a few millimetres until contact, the predictor is usable for comparing edits on rim clearance.

```python
def mat_to_quat(R):
    """rotation matrices [...,3,3] -> quaternion (x,y,z,w), w>=0 convention first; sign fixed later"""
    m00, m11, m22 = R[..., 0, 0], R[..., 1, 1], R[..., 2, 2]
    q = np.zeros(R.shape[:-2] + (4,))
    tr_ = m00 + m11 + m22
    # robust branch-wise
    c0 = tr_ > 0; s = np.sqrt(np.maximum(tr_ + 1.0, 1e-12)) * 2
    q[..., 3] = np.where(c0, 0.25 * s, 0); q[..., 0] = np.where(c0, (R[..., 2, 1] - R[..., 1, 2]) / s, 0)
    q[..., 1] = np.where(c0, (R[..., 0, 2] - R[..., 2, 0]) / s, 0); q[..., 2] = np.where(c0, (R[..., 1, 0] - R[..., 0, 1]) / s, 0)
    c1 = (~c0) & (m00 > m11) & (m00 > m22); s1 = np.sqrt(np.maximum(1.0 + m00 - m11 - m22, 1e-12)) * 2
    c2 = (~c0) & (~c1) & (m11 > m22); s2 = np.sqrt(np.maximum(1.0 + m11 - m00 - m22, 1e-12)) * 2
    c3 = (~c0) & (~c1) & (~c2); s3 = np.sqrt(np.maximum(1.0 + m22 - m00 - m11, 1e-12)) * 2
    for c, s_, vals in ((c1, s1, ((R[..., 2, 1] - R[..., 1, 2]) / s1, 0.25 * s1, (R[..., 0, 1] + R[..., 1, 0]) / s1, (R[..., 0, 2] + R[..., 2, 0]) / s1)),
                        (c2, s2, ((R[..., 0, 2] - R[..., 2, 0]) / s2, (R[..., 0, 1] + R[..., 1, 0]) / s2, 0.25 * s2, (R[..., 1, 2] + R[..., 2, 1]) / s2)),
                        (c3, s3, ((R[..., 1, 0] - R[..., 0, 1]) / s3, (R[..., 0, 2] + R[..., 2, 0]) / s3, (R[..., 1, 2] + R[..., 2, 1]) / s3, 0.25 * s3))):
        w_, x_, y_, z_ = vals
        q[..., 3] = np.where(c, w_, q[..., 3]); q[..., 0] = np.where(c, x_, q[..., 0]); q[..., 1] = np.where(c, y_, q[..., 1]); q[..., 2] = np.where(c, z_, q[..., 2])
    return q

Rtool = rotz(-45.0)
for r in (0, 1):
    q = obs_tr[:, :, F[f'robot{r}_joint_pos']]
    _, R7w = fk_eef(q, r); Re_fk = R7w @ Rtool
    qf = mat_to_quat(Re_fk); qo = obs_tr[:, :, F[f'robot{r}_eef_quat']]; qs = obs_tr[:, :, F[f'robot{r}_eef_quat_site']]
    sgn = np.sign((qf * qo).sum(-1, keepdims=True))
    print(f'robot{r}: |fk quat - eef_quat| up to sign: max', np.abs(qf * sgn - qo).max(), ' share needing sign flip', (sgn < 0).mean())
    print('   eef_quat mean', qo.reshape(-1, 4).mean(0), ' min', qo.reshape(-1, 4).min(0), ' max', qo.reshape(-1, 4).max(0))
    print('   eef_quat_site mean', qs.reshape(-1, 4).mean(0), ' min', qs.reshape(-1, 4).min(0), ' max', qs.reshape(-1, 4).max(0))
    for name, cand in (('same', qo), ('neg', -qo)):
        print(f'   site vs {name}: max diff', np.abs(qs - cand).max())
    sg2 = np.sign((qs * qo).sum(-1)); print('   site = +-eef_quat? max diff up to sign', np.abs(qs - qo * sg2[..., None]).max(), ' share with sign -1:', (sg2 < 0).mean())
    # which component's sign is fixed for each field?
    print('   sign of components (share >0): eef_quat', (qo.reshape(-1, 4) > 0).mean(0), ' site', (qs.reshape(-1, 4) > 0).mean(0))
    print('   normalised std of eef_quat fields', sd[F[f'robot{r}_eef_quat']], ' site', sd[F[f'robot{r}_eef_quat_site']])
print('pot_quat ranges: min', obs_tr[..., 3:7].reshape(-1, 4).min(0), ' max', obs_tr[..., 3:7].reshape(-1, 4).max(0), ' target min', obs_tg[..., 3:7].reshape(-1, 4).min(0), ' max', obs_tg[..., 3:7].reshape(-1, 4).max(0))
```