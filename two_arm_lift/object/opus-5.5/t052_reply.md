HYPOTHESIS: The target pot is ~20% larger (wall/rim 1.4 cm further out, 2.8 cm higher). The policy's training absolute approach path reaches rim height ~3 cm too far inward, so the fingers jam on the rim and never close, and the hold height is marginal.

Run 51 explains the main surrogate errors:
- **eef_quat_site:** follows a w ≥ 0 sign convention, so its y-component flips for robot0. eef_quat is sign-continuous instead.
- **Gripper:** the free-space data barely constrain the dependence on action, because the action is ≈ −1 early.

I will (i) apply the w ≥ 0 rule to eef_quat_site, and (ii) use the per-joint fitted dynamics including u_prev. For (iii), I model each finger as tracking an action-dependent target position, g_target = 0.02 − 0.02·a, and fit the tracking rate on non-grasp steps 0-80. Then I re-validate closed-loop against the recorded training and target episodes. Success would be ≤~1 cm median error at t≤20 in training. Target divergence should appear only once the rim contact happens (t≈15).

```python
# gripper target-tracking model fit
GM2 = {}
for r in (0,1):
    gq = sl('robot%d_gripper_qpos'%r); gvs = sl('robot%d_gripper_qvel'%r)
    G = Otr[:, :, gq][..., 0]; GV = Otr[:, :, gvs][..., 0]; GA = Atr[:, :, 8*r+7]
    m = ~(Ptr[:, 1:-1, 2+r] | Ptr[:, :-2, 2+r]); m[:, 80:] = False
    m &= ~(Ptr[:, 1:-1, r])   # not within reach (no handle contact likely)
    tgt = 0.02 - 0.02*GA[:, 1:-1]
    X = np.stack([(tgt - G[:, 1:-1])[m], GV[:, 1:-1][m], np.ones(m.sum())], 1)
    y1 = (G[:, 2:] - G[:, 1:-1])[m]; y2 = GV[:, 2:][m]
    c1 = np.linalg.lstsq(X, y1, rcond=None)[0]; c2 = np.linalg.lstsq(X, y2, rcond=None)[0]
    GM2[r] = (c1, c2)
    print("gripper", r, "dq coef [tgt-g, gv, 1]", np.round(c1,4), "R2", round(1-np.var(y1-X@c1)/np.var(y1),3), "| qvel coef", np.round(c2,4), "R2", round(1-np.var(y2-X@c2)/np.var(y2),3), "n", m.sum())
def quat_site_rule(Rm):
    qq = Rot.from_matrix(Rm).as_quat(); qq[qq[:,3] < 0] *= -1; return qq
def surrogate(W, O0, T=40, edit_obs=None):
    n = len(O0); O = O0.copy(); traj = [O.copy()]; acts = []
    st = {r: dict(q=O[:, cs[r][0]].copy(), v=O[:, sl('robot%d_joint_vel'%r)].copy(), up=np.zeros((n,7)),
                  g=O[:, sl('robot%d_gripper_qpos'%r)][:,0].copy(), gv=O[:, sl('robot%d_gripper_qvel'%r)][:,0].copy()) for r in (0,1)}
    for t in range(T):
        a = np.clip(np.asarray(policy_act(W, O)), -1, 1); acts.append(a)
        O = O.copy()
        for r in (0,1):
            s = st[r]; u = 0.05*a[:, 8*r:8*r+7]
            qn = s['q'].copy(); vn = s['v'].copy()
            for j in range(7):
                c1, c2 = JM[r][j][0], JM[r][j][1]
                qn[:, j] = s['q'][:, j] + c1[0]*s['v'][:, j] + c1[1]*u[:, j] + c1[2]*s['up'][:, j]
                vn[:, j] = c2[0]*s['v'][:, j] + c2[1]*u[:, j] + c2[2]*s['up'][:, j]
            acc = 0.55*(vn - s['v'])/dt
            c1g, c2g = GM2[r]; tgt = 0.02 - 0.02*a[:, 8*r+7]
            gn = np.clip(s['g'] + c1g[0]*(tgt - s['g']) + c1g[1]*s['gv'] + c1g[2], 0, 0.0397)
            gvn = c2g[0]*(tgt - s['g']) + c2g[1]*s['gv'] + c2g[2]
            s.update(q=qn, v=vn, up=u, g=gn, gv=gvn)
            p, Rm = fk(qn, r)
            O[:, cs[r][0]] = qn; O[:, cs[r][1]] = np.cos(qn); O[:, cs[r][2]] = np.sin(qn)
            O[:, sl('robot%d_joint_vel'%r)] = vn; O[:, sl('robot%d_joint_acc'%r)] = acc
            O[:, cs[r][3]] = p
            O[:, sl('robot%d_eef_quat'%r)] = quat_like(Rm @ QOFF[r], O[:, sl('robot%d_eef_quat'%r)])
            O[:, sl('robot%d_eef_quat_site'%r)] = quat_site_rule(Rm @ QOFFS[r])
            O[:, sl('robot%d_gripper_qpos'%r)] = np.stack([gn, -gn],1); O[:, sl('robot%d_gripper_qvel'%r)] = np.stack([gvn, -gvn],1)
            O[:, sl('gripper%d_to_handle%d'%(r,r))] = O[:, sl('handle%d_xpos'%r)] - p
        traj.append(O.copy())
    return np.stack(traj, 1), np.stack(acts, 1)
for name, Orec in [('TRAIN', Otr), ('TARGET', Otg)]:
    TR, _ = surrogate(Wo, Orec[:, 0], T=30)
    for r in (0,1):
        err = np.linalg.norm(TR[:, :, cs[r][3]] - Orec[:, :31, cs[r][3]], axis=-1)*100
        print(name, "robot", r, "median eef err cm t=5,10,15,20,25,30:", np.round(np.median(err[:, [5,10,15,20,25,30]],0),2), " 90pct:", np.round(np.percentile(err[:, [5,10,15,20,25,30]],90,0),2))
xs = normalize(TR[:, 1:6].reshape(-1,119)) if False else None
TR, _ = surrogate(Wo, Otr[:, 0], T=6)
e = np.abs(normalize(TR[:, 1:6].reshape(-1,119)) - normalize(Otr[:, 1:6].reshape(-1,119))).mean(0)
print({k: e[v].max().round(3) for k, v in F.items() if e[v].max() > 0.05})
```