HYPOTHESIS: robot0's gripper in the target environment actuates at about 0.53× the training speed, so the trained arm schedule lifts before robot0's fingers have closed. The repair should reproduce the training-environment closing time in the target, and the remaining question is which gate does this most uniformly.

Unit 0 did not deliver what its medians suggested. Its hover high-close rate is 29% (worse than best_3), so hover approaches pass through unit-0-active states before reaching the plateau. All the candidates so far sit on one trade-off curve between late closes and early-high closes. A crude cost model (P(fail | high) ≈ 0.7, about 0.1 per late episode) ranks them within roughly 2-3 points of each other, smaller than the model's uncertainty. A cleaner yardstick uses the training environment directly, where the original policy succeeds 87.5% of the time on these seeds: how closely does each candidate, with the target gripper, reproduce each episode's training closing time? I will compute, on the 100 training trajectories, the lag between the target-gripper closing time under each candidate and the training-gripper closing time under the original. I then tabulate the share of episodes within ±3 steps, moderately off (3-6), and far off (>6), early versus late, split by hover. The candidate with the largest well-timed share and the fewest far-early closes during approach is the most train-like and most defensible.

```python
def lag_dist(Wd, thr=0.03):
    gs,_ = sim_gripper(Wd, obs_tr, rg, ag); tc = first_below(gs, thr, 5)
    ok = (tc>=0)&(tc_tr>=0); lag = (tc-tc_tr).astype(float); lag[~ok]=np.nan; return lag
bins_l = [(-1e9,-6.5),(-6.5,-3.5),(-3.5,3.5),(3.5,6.5),(6.5,1e9)]
allc = {'orig':W_orig,'best3':Wc3,'F1g.35':two_term(0.35,17,0),'F1g.50':two_term(0.5,17,0),'C1 V.50':C['C1 V.50'],'C2 A.2+V.35':C['C2 A.2+V.35'],'D2 U0.3+V.2':C2_['D2 U0.3+V.2']}
LAG={}
print('cand        |  <-6  -6..-4  ±3  +4..+6  >+6 | median | hover: <-6 ±3 >+6 | nonhover: <-6 ±3 >+6')
for nm,Wd in allc.items():
    lag = lag_dist(Wd); LAG[nm]=lag; v=~np.isnan(lag)
    fr = [np.mean((lag[v]>lo_)&(lag[v]<=hi_)) for lo_,hi_ in bins_l]
    hv = v&hov_ep; nh = v&~hov_ep
    fh = lambda m,lo_,hi_: np.mean((lag[m]>lo_)&(lag[m]<=hi_))
    print(f'{nm:12s}| '+' '.join(f'{x:.2f}' for x in fr)+f' | {np.nanmedian(lag):+.1f} | {fh(hv,-1e9,-6.5):.2f} {fh(hv,-3.5,3.5):.2f} {fh(hv,6.5,1e9):.2f} | {fh(nh,-1e9,-6.5):.2f} {fh(nh,-3.5,3.5):.2f} {fh(nh,6.5,1e9):.2f}')
```