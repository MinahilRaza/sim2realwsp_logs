HYPOTHESIS: The target pot is about 20% larger and heavier, with a higher rim and handles further out. The policy's approach lands the open fingers on the rim inside the bar and presses down; the heavy pot does not slide, so the gripper parks. The hold set point, tuned to the smaller pot, also leaves the pot only marginally above 10 cm.

The surrogate core does not use its `edit_obs` hook, so I'll write a small hold-specific variant. It starts from recorded hold states, where the pot is held still, so the original policy's action there exactly balances the pot load. I'll treat that action as a constant load-equivalent offset in the joint model, so the original network starts in equilibrium and any edit's extra command drives motion relative to it. The pot and handles are carried rigidly with the mean gripper displacement, and the gripper openings are frozen at their holding values. Comparing the original, E1 alone and WG4 over 100 steps (5 s) then gives a differential estimate of how far the edited policy raises the held pot. It also shows whether it settles (bounded rise, small difference between arms) or drifts. I expect a bounded rise of roughly 1-3 cm for E1 and WG4 and no drift for the original; unbounded drift would mean E1 needs to be weakened.

```python
def surrogate_hold(W, O0, T=100, Wload=None):
    Wload = Wo if Wload is None else Wload
    n = len(O0); O = O0.copy()
    aload = np.clip(np.asarray(policy_act(Wload, O0)), -1, 1)
    st = {r: dict(q=O[:, cs[r][0]].copy(), v=O[:, sl('robot%d_joint_vel'%r)].copy(), up=np.zeros((n,7))) for r in (0,1)}
    p_start = {r: O[:, cs[r][3]].copy() for r in (0,1)}
    pot0 = O[:, 0:3].copy(); hd0 = {r: O[:, sl('handle%d_xpos'%r)].copy() for r in (0,1)}
    zs_ = []
    for t in range(T):
        a = np.clip(np.asarray(policy_act(W, O)), -1, 1)
        O = O.copy(); P = {}
        for r in (0,1):
            s = st[r]; u = 0.05*(a[:, 8*r:8*r+7] - aload[:, 8*r:8*r+7])
            qn = s['q'].copy(); vn = s['v'].copy()
            for j in range(7):
                c1, c2 = JM[r][j][0], JM[r][j][1]
                qn[:, j] = s['q'][:, j] + c1[0]*s['v'][:, j] + c1[1]*u[:, j] + c1[2]*s['up'][:, j]
                vn[:, j] = c2[0]*s['v'][:, j] + c2[1]*u[:, j] + c2[2]*s['up'][:, j]
            acc = 0.55*(vn - s['v'])/dt
            s.update(q=qn, v=vn, up=u)
            p, Rm = fk(qn, r); P[r] = p
            O[:, cs[r][0]] = qn; O[:, cs[r][1]] = np.cos(qn); O[:, cs[r][2]] = np.sin(qn)
            O[:, sl('robot%d_joint_vel'%r)] = vn; O[:, sl('robot%d_joint_acc'%r)] = acc
            O[:, cs[r][3]] = p
            O[:, sl('robot%d_eef_quat'%r)] = quat_like(Rm @ QOFF[r], O[:, sl('robot%d_eef_quat'%r)])
            O[:, sl('robot%d_eef_quat_site'%r)] = quat_site_rule(Rm @ QOFFS[r])
        disp = 0.5*((P[0] - p_start[0]) + (P[1] - p_start[1]))
        O[:, 0:3] = pot0 + disp
        for r in (0,1):
            O[:, sl('handle%d_xpos'%r)] = hd0[r] + disp; O[:, sl('gripper%d_to_handle%d'%(r,r))] = O[:, sl('handle%d_xpos'%r)] - P[r]
        zs_.append(np.stack([P[0][:, 2] - p_start[0][:, 2], P[1][:, 2] - p_start[1][:, 2]], 1))
    return np.stack(zs_, 1)*100   # cm, (n, T, 2)
def hold_starts(Oarr, D, t0=200):
    ok_ = [e for e in range(len(Oarr)) if D['phases'][e, t0, 2] and D['phases'][e, t0, 3] and D['phases'][e, t0, 4]]
    return Oarr[ok_, t0]
for nm_, Oarr, D in [('TARGET', Otg, tg), ('TRAIN', Otr, tr)]:
    O0h = hold_starts(Oarr, D); print(f"{nm_}: {len(O0h)} hold starts")
    for wn_, W_ in [('orig', Wo), ('E1', WV), ('WG4', WG4)]:
        Z = surrogate_hold(W_, O0h, T=100)
        zm = Z.mean(2)
        print(f"   {wn_:5s} mean-arm rise cm t10 {np.median(zm[:,9]):5.2f} t30 {np.median(zm[:,29]):5.2f} t60 {np.median(zm[:,59]):5.2f} t100 {np.median(zm[:,99]):5.2f} (p10 {np.percentile(zm[:,99],10):5.2f}, p90 {np.percentile(zm[:,99],90):5.2f}) | r0-r1 diff t100 {np.median(Z[:,99,0]-Z[:,99,1]):5.2f} | late slope cm/step {np.median(zm[:,99]-zm[:,89])/10:.4f}")
```