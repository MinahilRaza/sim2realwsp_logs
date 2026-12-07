HYPOTHESIS: The 1.2x larger target pot puts the handle bar 2.8 cm higher and 1.4 cm farther out. The policy's feedforward reach brings the fingers to bar height too early and too far inward, so they land on the bar or rim. Its joint-configuration height set point is 2.8 cm too low for the larger pot, which also holds the pot too low.

Run 73 raised two concerns about the configuration-shift fix:
- A full 2.8 cm perceived shift changes joint actions a lot: mean |Δa| 0.43 on target states, far more than the modest height-command changes seen before. It may push the network into unusual joint combinations rather than acting as a clean set-point change.
- The pot-size cue drifts with pot tilt in training (mean -0.11 cm, sd 0.36 cm), so gating isn't exactly neutral there. The cos/sin linearisation also adds about 0.08 of action error.

Its approach benefit is small (predicted stuck about 0.30/0.26), and adding a drive helps only modestly.

Before committing, I'll check what the 2.8 cm configuration shift does in Cartesian terms on recorded target approach and hold states: commanded grip-site translation and hand rotation. If most of the 0.43 joint change is rotation or null-space motion, the shift is not a clean height set point, and a smaller or output-side implementation is preferable. If it is mostly a clean upward correction, the shift is sound.

```python
def cmd_twist(obs, W, r):
    a = policy_act(W, obs)[..., 8*r:8*r+7]*0.05
    J6r = jac6(QG[r], r)
    tw = a @ J6r.T          # (n,6): translation (m) + rotation (rad) per step command
    return tw, a
for phase_nm, mfun in [('approach t10-40 pre-grasp', lambda D: (np.cumsum(D['phases'][...,2]|D['phases'][...,3],1)==0) & (np.arange(500)[None,:]>=10) & (np.arange(500)[None,:]<40)),
                       ('held', lambda D: D['phases'][...,2] & D['phases'][...,3] & D['phases'][...,4])]:
    m = mfun(tg); O_ = tg['obs'][m][::2]
    Op = perceive_parts(O_, 0.028, ('q','eef'))
    for r in (0,1):
        tw0,a0 = cmd_twist(O_, Wc, r); tw1,a1 = cmd_twist(Op, Wc, r)
        d = tw1-tw0
        print(f'{phase_nm:26s} r{r} n={len(O_)}: mean d trans {d[:,:3].mean(0).round(4)} |d trans| {np.linalg.norm(d[:,:3],axis=1).mean():.4f} |d rot| {np.linalg.norm(d[:,3:],axis=1).mean():.4f} | base |trans| {np.linalg.norm(tw0[:,:3],axis=1).mean():.4f} |rot| {np.linalg.norm(tw0[:,3:],axis=1).mean():.4f} | mean|da| {np.abs(a1-a0).mean()/0.05:.3f}')
```