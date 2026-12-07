HYPOTHESIS: The target pot is scaled 1.2x, so its handles sit 2.8 cm higher and 1.4 cm farther out. The policy's approach follows a fixed, feedforward path in absolute space. In the bar frame that path starts 3.2 cm lower (4.9 vs 8.1 cm above the bar), so the gripper reaches bar height about 10 steps early while still about 6 cm radially inward. It ends on the bar top or rim (stalling at about +1.4 cm, rad -4.5 cm).

The recorded paths confirm the picture. In training the gripper moves on a straight ~45° line in the bar frame, from (-7.2, +8.1) cm to (-1, +0.9) at step 30. The target arms move with the same speeds, but the path is shifted down about 3 cm relative to the bar, and they stall at t≈20-25. The main descent joints are deeply saturated: robot0 joint1 pre-clip is about +3.0 and joint5 about +1.6. That explains why the gated drives of amplitude 0.4-0.6 in B and C left the approach unchanged.

Before designing more weight edits, I will test with the closed-loop model whether any drive can fix the crossing. I'll add an oracle upward drive outside the network:
- **Constant:** a cue-only bias.
- **Phase-gated:** active only while the gripper is more than about 3 cm horizontally from its handle.

I'll try several amplitudes and also an up+out direction. If no oracle drive moves the crossing radius from about -5.8 toward about -3 cm (lowering Pst) without causing hovering, the additive-drive route is dead and I need another mechanism. If one works, its gate and amplitude tell me what the network edit must implement.

```python
print('Jz', {r: np.round(Jz[r],3) for r in (0,1)})
print('DQV up+out', {r: np.round(DQV[('up+out',r)],3) for r in (0,1)})
nzz = {r: np.abs(Jz[r]).max() for r in (0,1)}
def run_oracle(D, eps, amp=0.0, gate='none', direc='z', T=61, W_=None):
    W_ = orig if W_ is None else W_
    pa = policy_act
    def pa2(Wx, obs_):
        a = pa(Wx, obs_).copy()
        for r in (0,1):
            g2 = obs_[..., 13+3*r:16+3*r]
            dxy = np.linalg.norm(g2[..., :2], axis=-1)
            gt = np.ones_like(dxy) if gate=='none' else np.clip((dxy-0.03)/0.02, 0, 1)
            vec = Jz[r]/nzz[r] if direc=='z' else DQV[('up+out',r)]/np.abs(DQV[('up+out',r)]).max()
            a[..., 8*r:8*r+7] = np.clip(a[..., 8*r:8*r+7] + amp*gt[...,None]*vec, -1, 1)
        return a
    globals()['policy_act'] = pa2
    try:
        P = {0:[],1:[]}
        for ep in eps:
            trj,_ = model_rollout(W_, D, ep, T=T); d0_,d1_ = handle_frame_path(trj); P[0].append(d0_); P[1].append(d1_)
    finally: globals()['policy_act'] = pa
    return {r: np.array(P[r]) for r in (0,1)}
for gate in ['none','dxy']:
    for direc in ['z','upout']:
        for amp in [0.5, 1.0, 2.0]:
            P = run_oracle(tg, range(20), amp, gate, direc)
            print(f'{gate:4s} {direc:5s} amp {amp}:', cross_stats(P))
```