HYPOTHESIS: robot0's gripper in the target environment actuates at about 0.53× the training speed, so the trained arm schedule lifts before robot0's fingers have closed. The original a7 already sits near its threshold on the 2 cm hover plateau (dithering between −0.7 and +0.2). That is why any anticipation offset of 0.3 or more risks plateau closes.

The time series explain the frontier. On the plateau the original pre-activation dithers just below zero. A constant offset (202/31 term about +0.35) therefore pushes it over, while the speed unit 238 is mostly low there, though noisy (0.01-0.4). In fast approaches (episode 19) the training close starts where pre-activation is about −0.36 at 7 steps lead, so an offset of about 0.3-0.4 there is physically right. Unit 238, however, already reads +0.44 from 11 cm out. That is harmless there only because a7 is around −0.9 to −1.3 at that distance. Seed 5 closed on the plateau in both environments and still succeeded, so plateau closes are not always fatal. Between the two balanced candidates, best_3 (202/31 + unit 17) and C2 (202/31 at 0.2 + unit 238 at 0.35), C2 has the better physical justification: lead distance proportional to descent speed instead of a pot-yaw code. Their offline proxies are about equal. I will run a final head-to-head: partial closing during far reach, retry suppression, hold/lift sign flips, per-seed target-trajectory closure timing, and the training-environment timing (training gripper, reported score). I will switch to C2 only if it is no worse on these checks.

```python
def full_check(nm, Wd):
    gs,_ = sim_gripper(Wd, obs_tr, rg, ag)
    farm = (d0_all>0.05).reshape(100,500)
    mg = np.array([gs[e][farm[e] & (np.arange(500)<max(tc_tr[e],1))].min() if (farm[e] & (np.arange(500)<max(tc_tr[e],1))).any() else np.nan for e in range(100)])
    pa = pre_out(Wd, obs_tr)[...,7].reshape(-1)
    # train env (train gripper) timing vs original train timing
    gtr,_ = sim_gripper(Wd, obs_tr, rt, at_); tct = first_below(gtr,0.03,5); lt = (tct-tc_tr).astype(float); lt[(tct<0)|(tc_tr<0)]=np.nan
    htr_t = hz_at_close(Wd, obs_tr, rt, at_)
    print(f'{nm:10s} far-reach min gap<0.06: {np.nanmean(mg<0.06):.2f} (<0.065 {np.nanmean(mg<0.065):.2f}) | retry->close {np.mean((pa_or[retry]<0)&(pa[retry]>0)):.3f} | hold flips {np.mean(np.sign(pa[holdm])!=np.sign(pa_or[holdm])):.4f} lift flips {np.mean(np.sign(pa[liftm])!=np.sign(pa_or[liftm])):.4f} | hold a7 p1 {np.percentile(pa[holdm],1):+.2f}')
    print(f'           TRAIN env (train gripper): lag median {np.nanmedian(lt):+.1f}, lag<-6 {np.nanmean(lt<-6):.2f}, high close {np.mean(htr_t<-0.012):.2f} (orig {np.mean(hz_at_close(W_orig,obs_tr,rt,at_)<-0.012):.2f})')
for nm,Wd in [('orig',W_orig),('best3',Wc3),('C2',C['C2 A.2+V.35'])]: full_check(nm, Wd)
gsC2,_ = sim_gripper(C['C2 A.2+V.35'], Ot, rg, ag)
print('target traj per seed (C2): seed succ | hz, tcl-trise  [best3 for ref]')
for e in range(20):
    op=np.where(gsC2[e]>0.07)[0]; c=np.where((gsC2[e]<0.042)&(np.arange(500)>op[0]))[0] if len(op) else []
    hzc = Ot[e,c[0],15] if len(c) else np.nan; tcc = c[0]-trise[e] if len(c) else -999
    print(f'{seeds_t[e]:3d} {int(succ_t[e])} | {hzc:+.3f} {tcc:+4d}  [{cl_tg["best3"][0][e]:+.3f} {cl_tg["best3"][1][e]-trise[e]:+4d}]  orig [{cl_tg["orig"][0][e]:+.3f} {cl_tg["orig"][1][e]-trise[e]:+4d}]')
```