HYPOTHESIS: In the target environment the handle lever is about 45 mm shorter (tip ends ~20 mm before the handle site instead of 25 mm beyond it), so the policy, which aims its palm and fingers at the handle site, only catches the lever tip, slips off at about 0.8-1.0 rad of handle turn, and the latch never releases.

The dependence of hook depth on the initial offset is a door-yaw effect (-56 mm/rad, R² 0.53), not a memory of the start: controlling for yaw, the translation-driven part of the initial offset has a slope of -0.03 ± 0.04 on hook depth and 0.00 on the crossing position, and its influence on hand position decays from 1.0 at step 0 to 0.32 at step 20 and 0.01 at step 30, well before the crossing at about step 42. So the edit's virtual start offset should be absorbed during the reach and the predicted target geometry stands: crossing clearance like training, hook overlap about 7 mm less than training (median 27 mm, 5th percentile 16 mm). The last physical uncertainty is force: the hand will push the lever at about 0.07 m from the latch axis instead of 0.12 m. I will test whether the measured joint loads during turning scale with 1/radius across training episodes (which would mean the handle spring is a real part of the load and can be extrapolated), and estimate from that what the load on the most loaded joints would be at 0.07 m. If the loads do not depend on radius, the spring is a minor contribution and force is not a concern.

```python
# joint loads (action units) during turning vs hand radius on the lever, training successes
LUt = LU_tr  # (100,499,7)
rows_l = []
for i in np.where(suc_tr)[0]:
    q = obs_trn[i, :-1, 13]; h_ = obs_trn[i, :-1, 6]
    for (lo_, hi_) in [(0.3, 0.7), (0.7, 1.1)]:
        mk = (q > lo_) & (q < hi_) & (h_ < 0.05)
        if mk.sum() < 5: continue
        r_ = 0.125 + loc_tr[i, :-1, 0][mk].mean()
        rows_l.append(dict(ep=i, qbin=lo_, r=r_, n=mk.sum(), **{f'L{j+1}': LUt[i][mk, j].mean() for j in range(7)}, **{f'a{j+1}': act_trn[i, :-1, j][mk].mean() for j in range(7)},
                           dqdt=np.diff(obs_trn[i, :, 13])[mk].mean() * 1e3))
dfl = pd.DataFrame(rows_l)
for qb_ in [0.3, 0.7]:
    d_ = dfl[dfl.qbin == qb_]
    print(f"q bin starting {qb_}: n eps {len(d_)}, r mean {d_.r.mean():.3f} sd {d_.r.std():.4f}")
    for j in [1, 2, 3, 4, 6]:
        sl, ic, rr, pp, se = stats.linregress(1.0 / d_.r, d_[f'L{j}'])
        print(f"   joint {j}: mean load {d_[f'L{j}'].mean():+.2f} (action {d_[f'a{j}'].mean():+.2f}) | load vs 1/r: slope {sl:+.4f} per (1/m), r={rr:+.2f}, p={pp:.2g} | extrapolated load at r=0.072: {ic + sl/0.072:+.2f}, at r=0.085: {ic + sl/0.085:+.2f}")
    sl, ic, rr, pp, se = stats.linregress(1.0 / d_.r, d_.dqdt); print(f"   handle rate (mrad/step) vs 1/r: slope {sl:+.3f}, r={rr:+.2f} | extrapolated at r=0.072: {ic + sl/0.072:.1f}")
# compare load between early-turn (small spring torque) and late-turn (large spring torque) at the same radius -> spring contribution
piv = dfl.pivot(index='ep', columns='qbin', values=['L1', 'L2', 'L3', 'L4', 'L6']).dropna()
print("mean change in load from q~0.5 to q~0.9 (spring torque +80%):", {c: round(float((piv[c][0.7] - piv[c][0.3]).mean()), 3) for c in ['L1', 'L2', 'L3', 'L4', 'L6']})
# target episodes that reached high q: load at the tip (r~0.10) for comparison
for i in [0, 1, 7, 19]:
    q = obs_tg[i, :-1, 13]; h_ = obs_tg[i, :-1, 6]; mk = (q > 0.7) & (q < 1.1) & (h_ < 0.05) & (np.arange(499) < 200)
    print(f"target ep{i}: r={0.125 + loc_tg[i, :-1, 0][mk].mean():.3f} loads j1..4,6: {np.round(LU_tg[i][mk][:, [0,1,2,3,5]].mean(0), 2)} actions {np.round(act_tg[i, :-1][mk][:, [0,1,2,3,5]].mean(0), 2)}")
```