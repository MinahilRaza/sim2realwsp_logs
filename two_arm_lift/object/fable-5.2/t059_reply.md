HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m), so its handles and rim sit about 2.8 cm higher and 1.4 cm further out; the policy's approach is one fixed diagonal motion timed for the training geometry, so from the same home pose it reaches bar-top height while still about 5 cm inside the handle, lands a finger on the rim or bar top and stalls; its absolute hold height also leaves a thinner lift margin.

Run 58 shows the rebuilt edit is better on every count. In the target the predicted clean-touchdown shares are 0.84 (robot0) and 0.74 (robot1) at x1.0, and they stay at 0.72 to 0.84 and 0.74 to 0.76 across x0.85 to x1.15 with at most 2% deadlock, so the strength window is no longer narrow. Training stays at 0.75 / 0.90 against 0.71 / 0.89 originally. The systematic loss of lifting effort is gone: in target hold states the intended vertical motion is 24.3 and 8.2 mm/step with A+B against 25.6 and 7.9 with B alone, and robot1's zero crossing still sits about 2.5 cm higher than originally. The residual footprint in grasped phases is zero on the median with a 5th-95th percentile range of about +-0.4 (robot0) and +-0.27 (robot1). To turn the clean-touchdown yardstick into an honest success estimate I now calibrate it on the recorded data: for every robot and episode in both environments, I take the pad clearance at the recorded touchdown and whether that robot grasps within 100 steps, binned by clearance. Applying those rates to the predicted clearance distributions gives an expected grasp rate for the original and edited policies. If the rates for marginal clearances differ strongly between training and target, the yardstick transfers poorly and my estimate needs a wide error bar.

```python
def rec_touch(obs, phases, b):
    out = {}
    for r in (0, 1):
        td = touchdown(obs.astype(float), r, b, tmax=120)
        gfirst = np.array([np.argmax(phases[e, :, 2 + r]) if phases[e, :, 2 + r].any() else 9999 for e in range(len(obs))])
        out[r] = dict(t=td['t'], sd=td['sd'], gfirst=gfirst)
    return out
RT_tr = rec_touch(obs_tr, tr['phases'], 0.07); RT_tg = rec_touch(obs_tg, tg['phases'], 0.084)
bins = [(-1, -0.015), (-0.015, -0.008), (-0.008, -0.003), (-0.003, 0.004), (0.004, 0.010), (0.010, 1)]
CAL = {}
for lab, RT in (('TRAIN recorded', RT_tr), ('TARGET recorded', RT_tg)):
    for r in (0, 1):
        t_, sd_, gf = RT[r]['t'], RT[r]['sd'], RT[r]['gfirst']; ok = t_ >= 0
        line = f'{lab} r{r}: touchdown found {ok.mean():.2f}, t med {np.median(t_[ok]):.0f} | P(grasp within 100 steps of touchdown) by clearance bin (mm): '
        for lo_, hi_ in bins:
            m_ = ok & (sd_ >= lo_) & (sd_ < hi_); g_ = (gf[m_] - t_[m_] <= 100)
            line += f'[{lo_*1000:.0f},{hi_*1000:.0f}) n={m_.sum()} p={g_.mean() if m_.sum() else np.nan:.2f} '
            CAL[(lab, r, lo_)] = (m_.sum(), g_.sum())
        print(line)
def expected_grasp(sd_pred, r, cal_lab):
    p_tot = 0.0
    for lo_, hi_ in bins:
        n_, g_ = CAL[(cal_lab, r, lo_)]; share = np.mean((sd_pred >= lo_) & (sd_pred < hi_))
        p_tot += share * ((g_ + 0.5) / (n_ + 1.0))
    return p_tot + 0.0 * np.mean(np.isnan(sd_pred))
print('\npredicted clearance at touchdown (mm) percentiles 5/25/50/75/95 and expected grasp rate using each calibration')
cases = dict(orig=RES['orig'], B=RES['B'], AB_new_085=RES2[0.85], AB_new_100=RES2[1.0], AB_new_115=RES2[1.15])
for nm, R_ in cases.items():
    for env in ('TARGET', 'TRAIN'):
        line = f'{nm:11s} {env:6s}: '
        for r in (0, 1):
            sd_ = R_[env]['td'][r]['sd']; sdv = sd_[~np.isnan(sd_)]
            line += f'r{r} sd {np.round(np.percentile(sdv, [5, 25, 50, 75, 95])*1000, 0)} E[grasp] train-cal {expected_grasp(sd_, r, "TRAIN recorded"):.2f} / target-cal {expected_grasp(sd_, r, "TARGET recorded"):.2f} | '
        print(line)
```