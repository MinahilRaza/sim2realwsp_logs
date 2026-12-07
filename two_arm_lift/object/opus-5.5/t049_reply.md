HYPOTHESIS: The target pot is ~20% larger: wall and rim sit 1.4 cm further out and 2.8 cm higher. The policy runs its training absolute approach path, which reaches rim height ~3 cm too far inward, so the inner finger jams on the rim and the gripper never closes. Lift height is also marginal because the hold set-point is absolute.

Run 48 validates a simple controller model. Each joint behaves as the analytic unit-mass, critically damped kp=50 system (dq = 0.035·v + 0.050·u, v' = 0.454·v + 1.76·u, fitted R² ≈ 1.0), as expected for robosuite's mass-matrix-decoupled joint impedance controller. eef_quat is FK rotation times a fixed offset, and joint_acc ≈ 0.55·Δv/dt. I will now assemble a free-space closed-loop surrogate of the approach (policy → joint model → FK → observation, pot static) and validate it by replaying recorded episodes from their t=0 observation. If its eef trajectories track the recorded ones to ~1 cm until first contact (t≈15-20), I can use it to compare candidate edits on all 100 initial states in target geometry. This check would refute the surrogate if it drifts by several cm before contact.

```python
# gripper model fit (free space, no grasp)
gq = sl('robot0_gripper_qpos'); gv = sl('robot0_gripper_qvel')
G = Otr[:, :, gq]; GV = Otr[:, :, gv]; GA = Atr[:, :, 7]
m = (~Ptr[:, :-1, 2]) & (G[:, :-1, 0] > 0.002) & (G[:, :-1, 0] < 0.038)
m[:, 15:] = False
X = np.stack([GV[:, :-1, 0][m], GA[:, :-1][m], np.ones(m.sum())], 1)
cg1 = np.linalg.lstsq(X, (G[:, 1:, 0]-G[:, :-1, 0])[m], rcond=None)[0]
cg2 = np.linalg.lstsq(X, GV[:, 1:, 0][m], rcond=None)[0]
print("gripper model dq:", np.round(cg1,4), " qvel':", np.round(cg2,4))
QOFF = {r: np.median(np.einsum('nji,njk->nik', fk(Otr[:, 0, cs[r][0]], r)[1], Rot.from_quat(Otr[:, 0, sl('robot%d_eef_quat'%r)]).as_matrix()),0) for r in (0,1)}
QOFFS = {r: np.median(np.einsum('nji,njk->nik', fk(Otr[:, 0, cs[r][0]], r)[1], Rot.from_quat(Otr[:, 0, sl('robot%d_eef_quat_site'%r)]).as_matrix()),0) for r in (0,1)}
def quat_like(Rm, ref):
    qq = Rot.from_matrix(Rm).as_quat(); s = np.sign((qq*ref).sum(-1, keepdims=True)); s[s==0]=1; return qq*s
def surrogate(W, O0, T=40, Afix=None):
    """closed-loop free-space rollout from obs O0 (n,119); pot static. returns obs traj (n,T+1,119), actions"""
    n = len(O0); O = O0.copy(); traj = [O.copy()]; acts = []
    st = {}
    for r in (0,1):
        st[r] = dict(q=O[:, cs[r][0]].copy(), v=O[:, sl('robot%d_joint_vel'%r)].copy(),
                     g=O[:, sl('robot%d_gripper_qpos'%r)].copy(), gv=O[:, sl('robot%d_gripper_qvel'%r)].copy())
    for t in range(T):
        a = np.clip(np.asarray(policy_act(W, O)), -1, 1); acts.append(a)
        O = O.copy()
        for r in (0,1):
            s = st[r]; u = 0.05*a[:, 8*r:8*r+7]
            qn = s['q'] + Ad[0,1]*s['v'] + Bd[0,0]*u; vn = Ad[1,1]*s['v'] + Bd[1,0]*u
            acc = 0.55*(vn - s['v'])/dt
            ga = a[:, 8*r+7]
            g0 = np.clip(s['g'][:,0] + cg1[0]*s['gv'][:,0] + cg1[1]*ga + cg1[2], 0, 0.04)
            gv0 = cg2[0]*s['gv'][:,0] + cg2[1]*ga + cg2[2]
            s['q'], s['v'], s['g'], s['gv'] = qn, vn, np.stack([g0, -g0],1), np.stack([gv0, -gv0],1)
            p, Rm = fk(qn, r)
            O[:, cs[r][0]] = qn; O[:, cs[r][1]] = np.cos(qn); O[:, cs[r][2]] = np.sin(qn)
            O[:, sl('robot%d_joint_vel'%r)] = vn; O[:, sl('robot%d_joint_acc'%r)] = acc
            O[:, cs[r][3]] = p
            O[:, sl('robot%d_eef_quat'%r)] = quat_like(Rm @ QOFF[r], O[:, sl('robot%d_eef_quat'%r)])
            O[:, sl('robot%d_eef_quat_site'%r)] = quat_like(Rm @ QOFFS[r], O[:, sl('robot%d_eef_quat_site'%r)])
            O[:, sl('robot%d_gripper_qpos'%r)] = s['g']; O[:, sl('robot%d_gripper_qvel'%r)] = s['gv']
            O[:, sl('gripper%d_to_handle%d'%(r,r))] = O[:, sl('handle%d_xpos'%r)] - p
        traj.append(O.copy())
    return np.stack(traj, 1), np.stack(acts, 1)
# validation
for name, Orec in [('TRAIN', Otr), ('TARGET', Otg)]:
    TR, _ = surrogate(Wo, Orec[:, 0], T=30)
    for r in (0,1):
        err = np.linalg.norm(TR[:, :, cs[r][3]] - Orec[:, :31, cs[r][3]], axis=-1)*100
        print(name, "robot", r, "median eef err cm at t=5,10,15,20,25,30:", np.round(np.median(err[:, [5,10,15,20,25,30]],0),2),
              " 90pct:", np.round(np.percentile(err[:, [5,10,15,20,25,30]],90,0),2))
```