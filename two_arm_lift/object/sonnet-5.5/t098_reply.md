HYPOTHESIS: The target pot is scaled 1.2x, so its handle bars sit 2.8 cm higher and 1.4 cm farther out. The policy's saturated feedforward approach has no height feedback relative to the handle, so it reaches bar height about 5 cm inward. The outer finger lands on top of the bar (or the inner finger on the rim), and the policy then presses down about 1.5× harder than it pushes outward, so friction holds the gripper in place. A secondary effect: it holds the pot about 2.8 cm lower than in training.

The gripper command depends almost entirely on height above `handle_xpos`, not on radial alignment: it says "close" below about +1 cm and "open" above, whatever the inward offset. A stall therefore looks to the policy like "not low enough yet", so the gripper command adds no information beyond height, and a strong lift gated by it would cause hovering.

A milder, physically grounded alternative is a cue-gated drive active only in the band 1-3.5 cm above the handle. It does not need to lift the gripper; it reduces the downward push so the existing outward push can slide the finger off the bar. The same drive would postpone the early-approach descent in the target, slow the final descent only modestly, and be inactive during hold (height ≤ +0.4 cm) and in training (cue ≈ 0).

Next I'll compute an upward joint direction from the Jacobian at the stalled target configurations, using all joints. The Jz direction removed robot1's outward motion, so I want one that leaves the horizontal motion unchanged. For both directions I'll report:
- the commanded vertical and outward motion in the recorded stalls,
- modelled crossings and hovering for the band-gated drive at several amplitudes.

The design is supported if some amplitude brings the outward-to-down ratio above about 1.5 in stalls and improves target crossings without hovering.

```python
UPS = {}
for r in (0,1):
    m_ = stalled_mask(tg, r); Ost = tg['obs'][m_][::10]
    Jm = np.mean([fd_jac(o_[19+50*r:26+50*r].astype(float), r) for o_ in Ost], 0)
    Bg = DYN[r][1]*0.05
    sol = np.linalg.pinv(Jm*Bg) @ np.array([0,0,1.0]); UPS[r] = sol/np.abs(sol).max()
    print(f'r{r} UPS {np.round(UPS[r],2)}  (Jz-norm {np.round(Jz[r]/nzz[r],2)})')
def stall_effect(vecs, amps):
    for r in (0,1):
        m_ = stalled_mask(tg, r); Ost = tg['obs'][m_]; Ost = Ost[rng_.choice(len(Ost),120,replace=False)]
        pc = preclip_all(orig, Ost); inward = -(Ost[:,13+3*r:15+3*r]); uin = inward/np.linalg.norm(inward,axis=-1,keepdims=True)
        s_=f' r{r}:'
        for amp in amps:
            p2 = pc.copy(); p2[:,8*r:8*r+7] += amp*vecs[r]; cw = cart_of(Ost, np.clip(p2,-1,1), r)
            s_ += f' a{amp}: z {cw[:,2].mean()*1000:+.1f} out {-(cw[:,:2]*uin).sum(-1).mean()*1000:+.1f} |'
        print(s_)
print('Jz dir stalls:'); stall_effect({r: Jz[r]/nzz[r] for r in (0,1)}, [0,0.5,1.0,1.5])
print('UPS dir stalls:'); stall_effect(UPS, [0,0.5,1.0,1.5])
def run_band(D, eps, amp, vecs, lo=0.01, hi=0.035, w=0.005, T=61):
    pa = policy_act
    def pa2(Wx, obs_):
        pc = preclip_all(Wx, obs_)
        cg = np.clip(cue(obs_)/0.0135, 0, 1)
        for r in (0,1):
            hz = -obs_[..., 15+3*r]
            gt = np.clip((hz-lo)/w+0.5,0,1)*np.clip((hi-hz)/w+0.5,0,1)*cg
            pc[..., 8*r:8*r+7] += amp*gt[...,None]*vecs[r]
        return np.clip(pc, -1, 1)
    globals()['policy_act'] = pa2
    try:
        P = {0:[],1:[]}
        for ep in eps:
            trj,_ = model_rollout(orig, D, ep, T=T); d0_,d1_ = handle_frame_path(trj); P[0].append(d0_); P[1].append(d1_)
    finally: globals()['policy_act'] = pa
    return {r: np.array(P[r]) for r in (0,1)}
for nm_, vv_ in [('Jz', {r: Jz[r]/nzz[r] for r in (0,1)}), ('UPS', UPS)]:
    for amp in [1.0, 1.5, 2.0]:
        print(f'band {nm_} amp {amp} TG', cross_stats(run_band(tg, range(20), amp, vv_)))
```