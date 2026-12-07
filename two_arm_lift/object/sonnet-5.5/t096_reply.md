HYPOTHESIS: The target pot is scaled 1.2x, so its handle bars sit 2.8 cm higher and 1.4 cm farther out. The policy's saturated feedforward approach has no height feedback relative to the handle, so it reaches bar height about 5 cm inward. The outer finger lands on top of the bar (or the inner finger on the rim), and the policy keeps pressing down, so the gripper stays stuck. A secondary effect: it holds the pot about 2.8 cm lower than in training.

The deficit gate built from horizontal distance does not work. In training, 60-90% of grasped and held states also exceed 2 cm. So `handle_xpos` is not the point where the bar is gripped, and horizontal distance cannot tell a stall from a correct grasp. Making it yaw-correct would take many repurposed units.

A cheaper gate would use the policy's own judgement, if the gripper command distinguishes the two cases. It should stay open while the gripper is misaligned on top of the bar, and switch to close once the gripper is correctly placed. Combined with "gripper low relative to the handle" and the cue (target-sized pot), that would give a recovery drive that is off in training, off once the policy decides to close, and off during hold.

I will check the following:
- Gripper pre-clip values in target stalls versus the 10 steps before successful grasp onsets in both environments.
- The typical height above the handle in held states.
- Whether a fixed linear readout of h0 reproduces the gripper pre-clip value (R²). That readout is something a single h1 gate unit can compute.

The gate is viable if stalls show a clearly negative gripper command, pre-grasp states a positive one, and the readout has R² > 0.8.

```python
def pregrasp_mask(D, r, k=10):
    m_ = np.zeros(D['obs'].shape[:2], bool)
    g_ = D['phases'][..., 2+r]
    for e_ in range(g_.shape[0]):
        on = np.where(g_[e_,1:] & ~g_[e_,:-1])[0]+1
        if g_[e_,0]: on = np.r_[0,on]
        for t_ in on[:3]:
            m_[e_, max(0,t_-k):t_] = True
    return m_
for env, D in [('TR',tr),('TG',tg)]:
    held_ = D['phases'][...,2]&D['phases'][...,3]&D['phases'][...,4]
    for r in (0,1):
        st_ = stalled_mask(D, r); pg_ = pregrasp_mask(D, r)
        O_ = D['obs']
        gpc_st = preclip_all(orig, O_[st_])[:, 8*r+7] if st_.any() else np.array([np.nan])
        gpc_pg = preclip_all(orig, O_[pg_])[:, 8*r+7]
        hz = -O_[..., 15+3*r]
        print(f'{env} r{r}: grip pre stalled mean {np.nanmean(gpc_st):+.2f} frac<0 {np.nanmean(gpc_st<0):.2f} | pregrasp mean {gpc_pg.mean():+.2f} frac<0 {np.mean(gpc_pg<0):.2f} | height above handle: held {np.median(hz[held_])*100:+.1f}cm pregrasp {np.median(hz[pg_])*100:+.1f} stalled {np.median(hz[st_])*100 if st_.any() else np.nan:+.1f}')
# linear readout of gripper preclip from h0 (fixed linearisation, not fitted)
Oall_ = np.concatenate([tr['obs'].reshape(-1,119)[::7], tg['obs'].reshape(-1,119)[::7]])
_,_,H0a,_,H1a,outa = policy_forward(orig, Oall_)
for r in (0,1):
    gk = orig['W2'][8*r+7]
    Jg = ((1-H1a**2)*gk).mean(0) @ orig['W1']          # average derivative d grip / d h0
    lin = H0a @ Jg; lin = lin - lin.mean() + outa[:, 8*r+7].mean()
    print(f'r{r} linear h0 readout of grip preclip: corr {np.corrcoef(lin, outa[:,8*r+7])[0,1]:.3f}, sign agreement {np.mean(np.sign(lin)==np.sign(outa[:,8*r+7])):.2f}')
```