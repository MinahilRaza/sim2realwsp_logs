HYPOTHESIS: The target pot is scaled 1.2x, so its handles sit 2.8 cm higher and 1.4 cm farther out. The policy's saturated feedforward approach has no height feedback relative to the handle and lands on the bar top or rim about 10 steps early; this causes most failures. A secondary effect: it holds the pot about 2.8 cm lower than in training, near the 10 cm threshold.

The breakdown of the target episodes splits the failures by mode:
- **Approach/grasp:** 9 of 10 failures never lift the pot (seeds 0, 1, 3, 4, 5, 7, 8, 9, 10). One or both arms reach the handle area early but never grasp.
- **Hold:** seed 11 lifts and holds, but ends at 9.7 cm.
- **Margin among successes:** several successful episodes hold at 10.4-12 cm (seed 21's median is 8.9 cm), so the hold margin is thin.

The approach therefore matters most. The last oracle test pushed along the hold-derived Jz direction, whose main components (joint1, joint5) are exactly the joints saturated during the approach. That is why amplitudes of 2-3 were needed.

I will compute an upward direction from the Jacobian at the actual early-approach target configurations, using only joints that are not saturated there:
- robot0: 0, 2, 3, 4
- robot1: 0, 3, 4, 5

For a given amplitude, a drive along unsaturated joints should change the motion fully. I will test it with the deficit-gated pre-clip oracle. If amplitudes of about 1 now raise the crossing and lower Pst clearly without hovering, an approach fix is feasible. If not, I will fall back to the hold-height fix alone.

```python
def fd_jac(q, r, eps_=1e-4):
    p0_,_ = fk_full(q[None], r); Jp = np.zeros((3,7))
    for j in range(7):
        q2 = q.copy(); q2[j]+=eps_; p2,_ = fk_full(q2[None], r); Jp[:,j] = (p2[0]-p0_[0])/eps_
    return Jp
Oe5 = tg['obs'][:, 3:15].reshape(-1,119)
pcE = preclip_all(orig, Oe5)
UPD = {}
for r in (0,1):
    qs_ = Oe5[:, 19+50*r:26+50*r]; Jm = np.mean([fd_jac(q_, r) for q_ in qs_[::6]], 0)
    satm = np.abs(pcE[:, 8*r:8*r+7]).mean(0)
    free = np.where(satm < 0.9)[0]
    Bg = DYN[r][1]*0.05          # rad per unit action (steady-state factor ignored)
    Jf = Jm[:, free]*Bg[free]
    sol = np.linalg.pinv(Jf) @ np.array([0,0,1.0])
    vec = np.zeros(7); vec[free] = sol; vec /= np.abs(vec).max()
    UPD[r] = vec
    print(f'r{r} mean|pre| {np.round(satm,2)} free {free}; up-dir (free joints) {np.round(vec,2)}; Jz-check dz per unit {(Jm@ (vec*Bg)) .round(4)}')
nzz2 = {r:1.0 for r in (0,1)}
def run_pre2(D, eps, amp, th=0.015, w=0.01, vecs=UPD, T=61, cue_gate=False):
    pa = policy_act
    def pa2(Wx, obs_):
        pc = preclip_all(Wx, obs_)
        for r in (0,1):
            g2 = obs_[..., 13+3*r:16+3*r]
            gt = np.clip((np.linalg.norm(g2[..., :2], axis=-1) + g2[...,2] - th)/w, 0, 1)
            if cue_gate: gt = gt*np.clip(cue(obs_)/0.0135, 0, 1)
            pc[..., 8*r:8*r+7] += amp*gt[...,None]*vecs[r]
        return np.clip(pc, -1, 1)
    globals()['policy_act'] = pa2
    try:
        P = {0:[],1:[]}
        for ep in eps:
            trj,_ = model_rollout(orig, D, ep, T=T); d0_,d1_ = handle_frame_path(trj); P[0].append(d0_); P[1].append(d1_)
    finally: globals()['policy_act'] = pa
    return {r: np.array(P[r]) for r in (0,1)}
for amp in [0.5, 1.0, 1.5]:
    print(f'free-up amp {amp} TG', cross_stats(run_pre2(tg, range(20), amp)))
    print(f'free-up amp {amp} TR', cross_stats(run_pre2(tr, range(40), amp)))
```