HYPOTHESIS: The 1.2x larger target pot puts the handle bar 2.8 cm higher and 1.4 cm farther out. The policy follows a learned reach path anchored to its joint configuration (being higher pushes it inward, being lower pushes it outward), calibrated to the training handle position. In the target this path brings the fingers to bar height while still inward, so they land on the bar or rim.

Run 74 showed the full joint-configuration perception shift is not a clean height correction. It changes the commanded hand rotation by about 50-130% of its normal size and changes the radial command strongly. The policy evidently reads its hand orientation from the individual joint angles, especially the wrist joints that my no-rotation shift moves.

Run 47 also explains the coupling seen in run 71. Being 2.8 cm higher makes the policy command inward motion (robot0 +0.006 in y). So any fix that keeps the arm higher also holds it back radially, unless the policy is told the path is shifted.

Next I'll construct a cleaner perceived shift using only the shoulder and elbow joints (0-3), leaving the wrist joints untouched. I'll test both pure +2.8 cm and +2.8 cm up plus 1.4 cm outward, which maps the target's absolute path onto the training path. I'll measure the commanded translation and rotation changes on recorded target states and the modelled approach crossing statistics. A good result is small rotation changes, with crossing steps and radial offsets moving toward training values (step 22-25, -2 to -3 cm).

```python
def dq_arm_only(r, dp, joints=(0,1,2,3)):
    J6r = jac6(QG[r], r); Jp = J6r[:3][:, list(joints)]
    dqs = np.linalg.pinv(Jp) @ dp
    dq = np.zeros(7); dq[list(joints)] = dqs
    p0,R0 = fk_full(QG[r][None],r); p1,R1 = fk_full((QG[r]+dq)[None],r)
    ang = np.degrees(np.arccos(np.clip((np.trace(R1[0]@R0[0].T)-1)/2,-1,1)))
    return dq, p1[0]-p0[0], ang
DQV = {}
for nm,dp0,dp1 in [('up',[0,0,0.028],[0,0,0.028]), ('up+out',[0,-0.014,0.028],[0,0.014,0.028])]:
    for r,dp in ((0,dp0),(1,dp1)):
        dq,real,ang = dq_arm_only(r, np.array(dp)); DQV[(nm,r)] = dq
        print(nm,'robot',r,'dq',dq.round(3),'real dp',real.round(4),'rot deg %.2f'%ang)
def perceive_dq(o, nm, scale=1.0):
    o = o.copy()
    for r in (0,1):
        b=50*r; q = o[...,19+b:26+b] - DQV[(nm,r)]*scale
        o[...,19+b:26+b]=q; o[...,26+b:33+b]=np.cos(q); o[...,33+b:40+b]=np.sin(q)
        p,_ = fk_full(DQV[(nm,r)][None]*0+QG[r][None], r)
    # eef perceived shift
    sh0 = np.array([0,0,0.028]) if nm=='up' else np.array([0,-0.014,0.028]); sh1 = np.array([0,0,0.028]) if nm=='up' else np.array([0,0.014,0.028])
    o[...,54:57] -= sh0*scale; o[...,104:107] -= sh1*scale
    return o
mA = (np.cumsum(tg['phases'][...,2]|tg['phases'][...,3],1)==0); mA[:, :10]=False; mA[:,40:]=False
OA = tg['obs'][mA][::2]
for nm in ['up','up+out']:
    for r in (0,1):
        tw0,_ = cmd_twist(OA, Wc, r); tw1,_ = cmd_twist(perceive_dq(OA,nm), Wc, r); d = tw1-tw0
        print(f'{nm:7s} r{r}: mean d trans {d[:,:3].mean(0).round(4)} |d rot| {np.linalg.norm(d[:,3:],axis=1).mean():.4f} (base rot {np.linalg.norm(tw0[:,3:],axis=1).mean():.4f})')
    P = run_paths2(tg, range(20), (0,0), 0.0, T=61) if False else None
    pa = policy_act
    globals()['policy_act'] = lambda W_,o_,nm=nm: pa(W_, perceive_dq(o_,nm))
    try:
        PP={0:[],1:[]}
        for ep in range(20):
            trj,_ = model_rollout(Wc, tg, ep, T=61); d0_,d1_ = handle_frame_path(trj); PP[0].append(d0_); PP[1].append(d1_)
    finally: globals()['policy_act'] = pa
    print(f'TARGET perceive {nm}:', cross_stats({r:np.array(PP[r]) for r in (0,1)}))
```