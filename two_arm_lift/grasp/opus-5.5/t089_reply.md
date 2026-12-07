HYPOTHESIS: robot0's gripper in the target environment actuates at about 0.53× the training speed, so the trained arm schedule lifts before robot0's fingers have closed. In some episodes the grip site is then above the handle when the fingers finally close, and those episodes mostly fail.

The real data gives an outcome-based yardstick that applies to both environments. Across both, when robot0's fingers become nearly closed (gap < 0.042) with the grip site more than 1.2 cm above the handle, grasp0 essentially never occurs at that moment and only 2 of 7 episodes succeed. Between −0.5 and +0.5 cm the success rate is 0.92 in train. In the original target rollouts these high closes occur in seeds 53 and 73 (both env-caused failures), and in 5 and 11. Those are late closes: the lift had already raised the grip site. So the hand height at closure captures both failure modes, too early (hover) and too late (lifted away), on one scale. I will evaluate each candidate with this measure on recorded trajectories, using the target gripper model. I will first validate it: the original policy simulated on the target trajectories should reproduce the real target distribution of closure height. Then I compare the fractions of closures above 1.2 cm and of well-placed closures for the original, best_3, uniform F1g at 0.35/0.45/0.5, and unit-17 alone.

```python
def hz_at_close(Wd, O, r=rg, a=ag, thr=0.042):
    gs,_ = sim_gripper(Wd, O, r, a); out=np.full(O.shape[0],np.nan)
    for e in range(O.shape[0]):
        op=np.where(gs[e]>0.07)[0]
        if len(op)==0: continue
        c=np.where((gs[e]<thr)&(np.arange(500)>op[0]))[0]
        if len(c): out[e]=O[e,c[0],15]
    return out
real_tg = np.array([x[2] for x in close_events(Ot,Ptg)])
mod_tg = hz_at_close(W_orig, Ot)
print('VALIDATION target traj, orig: real hz', np.round(real_tg,3).tolist()); print('                         model hz', np.round(mod_tg,3).tolist())
print('corr', np.corrcoef(real_tg, mod_tg)[0,1].round(2))
cands_['B17.20'] = two_term(0, 17, 0.2)
def summ(h):
    return f'high(<-1.2cm) {np.mean(h<-0.012):.2f}  mid(-1.2..-0.5) {np.mean((h>=-0.012)&(h<-0.005)):.2f}  ok {np.mean(h>=-0.005):.2f}  nan {np.mean(np.isnan(h)):.2f}'
for nm,Wd in cands_.items():
    htr = hz_at_close(Wd, obs_tr); htg = hz_at_close(Wd, Ot)
    print(f'{nm:7s} TRAIN-traj {summ(htr)} | hover eps high {np.mean(htr[hov_ep]<-0.012):.2f} nonhover high {np.mean(htr[~hov_ep]<-0.012):.2f} || TARGET-traj high {np.mean(htg<-0.012):.2f} ok {np.mean(htg>=-0.005):.2f}')
```