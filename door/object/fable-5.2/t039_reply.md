HYPOTHESIS: The target handle lever is shorter (about 105 mm instead of 150 mm, ending about 20 mm before the handle site) and lower on top, while handle_pos is unchanged, so the policy's palm lands beyond the lever tip, the fingers no longer straddle and hook the lever, and the hand slides off before the latch releases.

Run 38 shows the network is sensitive to all joint inputs, including the two narrow-range wrist joints (a one-sigma change of joint 4 changes the command by 11-16 mm/step; joint 6 mostly affects the gripper, 0.16-0.37 per sigma). That changes how I should judge the joint part of the edit. The policy commands all seven joints directly, so in closed loop it will bring its perceived joints to their habitual values; the true joints then equal habitual plus A·shift, where A is the joint-injection matrix I choose. So A does not need to match a minimum-norm inverse-kinematics solution; it needs to be kinematically consistent: moving the joints by A·shift must move the hand by the intended 45 mm along the lever with little rotation, at the configurations the policy visits. I will therefore evaluate candidate A matrices by exactly that (realised hand displacement and rotation when the joints are offset by A·shift from on-policy configurations, by phase), and add a candidate that is the best constant right-inverse of the arm Jacobian in that sense, computed from the robot kinematics only.

```python
# kinematic consistency of a joint-injection matrix A: true joints = habitual + A*Delta  ->  realised hand displacement and rotation
def realised(Aq, O, delta):
    # Aq: 7x3 (joint change per metre of desired hand displacement), delta: desired displacement [N,3]
    q2 = O[:, 14:21] + delta @ Aq.T
    p0_, R0_ = fk_full(O[:, 14:21]); p1_, R1_ = fk_full(q2)
    dR = np.einsum('nij,nkj->nik', R1_, R0_)
    ang = np.arccos(np.clip((np.trace(dR, axis1=1, axis2=2) - 1) / 2, -1, 1))
    return p1_ - p0_, ang
# best constant right-inverse in least-squares sense over on-policy configurations (robot kinematics only):
# minimise sum_i w_i || J6(q_i) a - e ||^2 for each desired direction e; horizontal columns weighted by cos^2(handle angle), vertical by sin^2
J6b = jac6(Ob[:, 14:21])[0]                                  # [N,6,7] on the balanced on-policy sample
ROT_W = 0.10                                                  # weight (metres per radian) putting rotation error on a length scale: 0.1 m lever arm
Sw = np.diag([1, 1, 1, ROT_W, ROT_W, ROT_W]).astype(float)
def best_right_inverse(weights, cols):
    JtJ = np.einsum('n,nki,kl,nlj->ij', weights, J6b, Sw @ Sw, J6b)
    E = np.zeros((6, 3)); E[:3] = np.eye(3)
    JtE = np.einsum('n,nki,kl,lc->ic', weights, J6b, Sw @ Sw, E)
    return np.linalg.solve(JtJ, JtE)[:, cols]
A_ls = np.zeros((7, 3)); A_ls[:, :2] = best_right_inverse(np.cos(qb) ** 2, [0, 1]); A_ls[:, 2] = best_right_inverse(np.sin(qb) ** 2, [2])[:, 0]
A_v1 = np.c_[Axy1, Az1]; A_v2 = np.c_[Axy2, Az2]
print('A_ls:\n', np.round(A_ls, 3))
CA = {'JBAR': JBAR, 'V1 (cos2/sin2 mean pinv)': A_v1, 'V2 (rest/turned mean pinv)': A_v2, 'LS right-inverse': A_ls}
for pname, mask in phases2.items():
    sel = sample_phase(mask & succ_mask, n=1500, seed=11); O = obs_tr[sel[:, 0], sel[:, 1]]
    l = lev_tr[sel[:, 0], sel[:, 1]]; nn = n_tr[sel[:, 0], sel[:, 1]]; up = np.cross(l, nn)
    print(f'=== {pname}: realised hand displacement for a desired -45 mm along the lever (mean [std]) and rotation')
    for cn, Aq in CA.items():
        dp, ang = realised(Aq, O, -0.045 * l)
        al = (dp * l).sum(1) * 1000; an = (dp * nn).sum(1) * 1000; au = (dp * up).sum(1) * 1000
        print(f'   {cn:28s} along {al.mean():6.1f} [{al.std():4.1f}]  normal {an.mean():5.1f} [{an.std():4.1f}]  up {au.mean():5.1f} [{au.std():4.1f}]  rotation {np.degrees(ang).mean():4.1f} deg [max {np.degrees(ang).max():4.1f}]')
```