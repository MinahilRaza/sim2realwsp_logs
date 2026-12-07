HYPOTHESIS: The target pot is about 20% larger and heavier, with a higher rim and handles further out. The policy's approach lands the open fingers on the rim inside the bar and presses down; the heavy pot does not slide, so the gripper parks. The policy's hold set point, tuned to the smaller pot, also leaves the pot only marginally above 10 cm.

Candidate 1 (E1 + band gate) is saved and backed up. Two questions remain. First, does E1 add anything beyond the gate? Second, robot1's E1 joint shift lowers its perceived height by only 1.8 cm in the hold pose instead of 2.8 cm, so the hold correction is weaker for robot1. I'll compute an alternative robot1 shift (E1b) solved at robot1's median hold pose and report its accuracy over hold and approach states. Then I'll compare hold-phase up commands and surrogate approach metrics for gate-only (no E1), E1 + gate and E1b + gate. If E1b brings robot1's hold shift to about -2.8 cm without hurting the approach, it is the better perception edit. If gate-only matches E1 + gate on the approach, E1's role is purely the hold height.

```python
# robot1 hold-pose median joint configuration (recorded holds, both envs)
def hold_q(Oarr, D, r):
    qs_ = []
    for e in range(len(Oarr)):
        ph_ = D['phases'][e]
        for t in range(150, 500, 5):
            if ph_[t, 2] and ph_[t, 3] and ph_[t, 4]: qs_.append(Oarr[e, t, cs[r][0]])
    return np.array(qs_)
qh1_all = np.concatenate([hold_q(Otr, tr, 1), hold_q(Otg, tg, 1)]); qh1_med = np.median(qh1_all, 0)
dq1b = planar_dq(qh1_med, 1)
qa1_all = np.concatenate([Otr[:, 15:36, cs[1][0]].reshape(-1, 7), Otg[:, 15:36, cs[1][0]].reshape(-1, 7)])
for nm_, dq_ in [('E1 r1 dq', DQV[1]), ('E1b r1 dq (hold pose)', dq1b)]:
    for setn, Q_ in [('hold', qh1_all), ('appr15-35', qa1_all), ('start', Otr[:, 0, cs[1][0]])]:
        p0_, _ = fk(Q_, 1); p1_, _ = fk(Q_ + dq_[None], 1); dz_ = (p1_ - p0_)*1000
        print(f"{nm_:22s} {setn:10s} dz mm {np.median(dz_[:,2]):6.1f} (p5 {np.percentile(dz_[:,2],5):6.1f}, p95 {np.percentile(dz_[:,2],95):6.1f}) |dxy| {np.median(np.linalg.norm(dz_[:,:2],axis=1)):4.1f}")
print('dq1b', np.round(dq1b, 4))
Ab, cb_ = affine_raw({0: DQV[0], 1: dq1b}); WVb = fold_into_W0(Wo, Ab, cb_)
WG2b = build_gate_band(WVb, L0U, L1U, mu0, mu1)
WG0 = build_gate_band(Wo, L0U, L1U, mu0, mu1)     # gate without E1 (means from E1 net; approx)
for nm_, Oarr, D in [('TRAIN hold', Otr, tr), ('TARGET hold', Otg, tg)]:
    Oh_ = hold_states(Oarr, D)
    print(f"{nm_}: up mm/step orig {np.round(up_cmd(Wo, Oh_).mean(0),2)} gate-only {np.round(up_cmd(WG0, Oh_).mean(0),2)} WG2 {np.round(up_cmd(WG2, Oh_).mean(0),2)} WG2b {np.round(up_cmd(WG2b, Oh_).mean(0),2)}")
for nm_, W_ in [('gate-only', WG0), ('WG2b', WG2b)]:
    for env_, O_ in [('TG', O0_tg), ('TR', O0_tr)]:
        TR_, AC_ = surrogate_pre(W_, O_, T=61); summarize4(env_+' '+nm_, TR_); summarize2(env_+' '+nm_, TR_, AC_)
```