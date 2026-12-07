HYPOTHESIS: robot0's gripper in the target environment actuates at about 0.53× the training speed. The fingers therefore reach the handle bar about 4 steps later than in training while the arm lift stays on schedule. The single-gate anticipation (202/31, offset 0.30) should restore contact timing.

The new edit, F1g at 0.30, is saved in /work/edited and /work/best_4; best_3 is kept as fallback. It changes only W2[7,31], W2[7,202] (−0.080 each) and b2[7] (+0.157). Offline it centres contact timing (median lag 0 for negative yaw, +2 for positive) with 62% of episodes within ±2 steps. Its high closes (7%) are lower than best_3's (12%), though above the original's 3%. The hold offset is −0.0004, there are no hold flips, and only 1.5% of retry states lose their open command. In the training environment it closes early (median −3 steps, high closes 23%), the expected reported cost of anticipating a slower gripper. Two checks remain. First, robustness: the 200 test episodes may face slightly different gripper speeds, so I recompute the contact lag with the target ramp rate varied from 0.09 to 0.15 (training: 0.211). Second, per-seed absolute contact timing on the real target trajectories against the training twins, especially for the env-caused failures. The fix is robust if the median lag stays within about ±2 steps across that range, with no more than a modest rise in the early tail.

```python
def lag_contact_r(Wd, r, a):
    gs,_ = sim_gripper(Wd, obs_tr, r, a); out=np.full(100,np.nan)
    for e in range(100):
        if g0_on[e]<0: continue
        op=np.where(gs[e]>0.07)[0]
        if len(op)==0: continue
        c=np.where((gs[e]<g0_gap[e]+0.002)&(np.arange(500)>op[0]))[0]
        if len(c): out[e]=c[0]-g0_on[e]
    return out
print('ramp r | orig median, ±2, <-5 | F1g.30 median, ±2, <-5, >+2 | best3 median, <-5')
for r_ in [0.09, 0.111, 0.13, 0.15, 0.211]:
    a_r = ag if r_<0.2 else at_
    res=[]
    for Wd in [W_orig, W30, Wc3]:
        lg=lag_contact_r(Wd, r_, a_r); v=~np.isnan(lg); res.append((np.nanmedian(lg), np.mean(np.abs(lg[v])<=2), np.mean(lg[v]<-5), np.mean(lg[v]>2)))
    print(f'{r_:.3f} | {res[0][0]:+.1f} {res[0][1]:.2f} {res[0][2]:.2f} | {res[1][0]:+.1f} {res[1][1]:.2f} {res[1][2]:.2f} {res[1][3]:.2f} | {res[2][0]:+.1f} {res[2][2]:.2f}')
# per-seed absolute contact timing on target trajectories vs twin real contact
gs30,_ = sim_gripper(W30, Ot, rg, ag); gso,_ = sim_gripper(W_orig, Ot, rg, ag)
print('seed succ | twin contact t (gap) | orig-model lag | F1g.30-model lag | real target lag')
for e in range(20):
    s=int(seeds_t[e])
    if g0_on[s]<0: print(s,'twin never grasps'); continue
    thr=g0_gap[s]+0.002
    def tfirst(gs_):
        op=np.where(gs_>0.07)[0]; c=np.where((gs_<thr)&(np.arange(500)>op[0]))[0] if len(op) else []; return c[0] if len(c) else -999
    greal = Ot[e,:,65]-Ot[e,:,66]
    print(f'{s:3d} {int(succ_t[e])} | {g0_on[s]:3d} ({g0_gap[s]:.3f}) | {tfirst(gso[e])-g0_on[s]:+4d} | {tfirst(gs30[e])-g0_on[s]:+4d} | {tfirst(greal)-g0_on[s]:+4d}')
```