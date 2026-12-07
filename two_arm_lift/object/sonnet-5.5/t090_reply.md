HYPOTHESIS: The target pot is scaled 1.2x, so its handles sit 2.8 cm higher and 1.4 cm farther out. The policy has no feedback on height relative to the handle. Its feedforward approach therefore runs about 3.4 cm below the approach line it follows in training (height above the bar ≈ inward offset), and it lands on the bar top or rim.

The true deficit (inward offset minus height above the bar) separates the environments clearly during the approach. It averages -0.1/-0.8 cm in training and +3.6/+3.1 cm in the target. The world-y proxy for the inward offset is poor, though: correlation 0.3-0.55, because the pot can be rotated by ±60°.

A yaw-independent alternative is the horizontal distance to the handle. A layer of tanh units can approximate that as the maximum of projections of gripper_to_handle_xy onto several fixed directions, each of which is linear in the observations. Before building anything into the weights, I'll test the idea with a correct oracle in the closed-loop model. The drive is added before clipping, gated by clip((dxy − z − θ)/w, 0, 1), in both environments. If target Pst drops well below 0.29/0.36 with little hovering and training crossings are nearly unchanged, the design is worth implementing. If it needs implausible amplitudes or causes hovering, it is refuted.

```python
print(inspect.getsource(model_rollout)[1500:3000])
def run_pre(D, eps, amp=0.0, th=0.015, w=0.01, direc='z', T=61, usexy=True):
    pa = policy_act
    def pa2(Wx, obs_):
        pc = preclip_all(Wx, obs_)
        for r in (0,1):
            g2 = obs_[..., 13+3*r:16+3*r]
            dxy = np.linalg.norm(g2[..., :2], axis=-1); zab = -g2[...,2]
            gt = np.clip((dxy - zab - th)/w, 0, 1)
            vec = Jz[r]/nzz[r] if direc=='z' else DQV[('up+out',r)]/np.abs(DQV[('up+out',r)]).max()
            pc[..., 8*r:8*r+7] += amp*gt[...,None]*vec
        return np.clip(pc, -1, 1)
    globals()['policy_act'] = pa2
    try:
        P = {0:[],1:[]}
        for ep in eps:
            trj,_ = model_rollout(orig, D, ep, T=T); d0_,d1_ = handle_frame_path(trj); P[0].append(d0_); P[1].append(d1_)
    finally: globals()['policy_act'] = pa
    return {r: np.array(P[r]) for r in (0,1)}
print('orig TR', cross_stats(run_pre(tr, range(40), 0.0)))
for direc in ['z','upout']:
    for amp in [1.0, 2.0, 3.0]:
        print(f'{direc} amp {amp} TG', cross_stats(run_pre(tg, range(20), amp, direc=direc)))
        print(f'{direc} amp {amp} TR', cross_stats(run_pre(tr, range(40), amp, direc=direc)))
```