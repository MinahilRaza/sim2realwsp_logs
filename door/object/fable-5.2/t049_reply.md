HYPOTHESIS: In the target environment the handle lever is about 45 mm shorter (tip ends ~20 mm before the handle site instead of 25 mm beyond it), so the policy, which aims its palm and fingers at the handle site, only catches the lever tip, slips off at about 0.8-1.0 rad of handle turn, and the latch never releases.

The free-space joint model fits well (R² above 0.99 for joints 1, 2, 4 and 6) and shows that during turning in training joint 2 runs at about 80% of its free speed (load 0.17-0.23 of an action of 0.99), while joint 4 carries a load of about 0.5 against an action of 0.8 and joint 3 is back-driven. So the arm is not stalled overall, but two joints are heavily loaded, and a 45 mm shift would raise the required force by about 1.6x. To decide whether turning is force-limited or speed-limited, I will use the natural variation inside the training data: the hand's radius on the lever varies by about 30% across episodes. If turning were force-limited, episodes with a smaller radius would turn the handle more slowly; if it is speed-limited, a smaller radius gives a faster angular rate. I will regress the turn duration (steps from 0.2 to 1.1 rad) and the handle angular rate on the hand radius, and also measure hand tangential speed against the free-space speed implied by the actions. This determines whether a full 45 mm shift is safe or whether a smaller shift is the better trade-off.

```python
def turn_metrics(obs, loc, suc):
    out = []
    for i in range(obs.shape[0]):
        q = obs[i, :, 13]
        ta = first_idx(q > 0.2); tb = first_idx(q > 1.1)
        if ta < 0 or tb < 0 or tb <= ta: out.append([np.nan] * 6); continue
        seg = slice(ta, tb)
        out.append([tb - ta, loc[i, seg, 0].mean(), loc[i, seg, 1].mean(), loc[i, seg, 2].mean(), (q[tb] - q[ta]) / (tb - ta), ta])
    return np.array(out)
tm_tr = turn_metrics(obs_trn, loc_tr, suc_tr); tm_tg = turn_metrics(obs_tg, loc_tg, suc_tg)
ok = ~np.isnan(tm_tr[:, 0]) & suc_tr
r_tr = 0.125 + tm_tr[ok, 1]
print("TRAIN successes n=%d: turn duration (steps 0.2->1.1 rad) mean %.1f sd %.1f min %d max %d" % (ok.sum(), tm_tr[ok, 0].mean(), tm_tr[ok, 0].std(), tm_tr[ok, 0].min(), tm_tr[ok, 0].max()))
print("  radius r (m): mean %.3f sd %.4f min %.3f max %.3f" % (r_tr.mean(), r_tr.std(), r_tr.min(), r_tr.max()))
from scipy import stats
for nm_, v_ in [('duration', tm_tr[ok, 0]), ('ang rate rad/step', tm_tr[ok, 4]), ('tangential speed r*rate (mm/step)', r_tr * tm_tr[ok, 4] * 1e3)]:
    sl, ic, rr, pp, se = stats.linregress(r_tr, v_)
    print(f"  {nm_:35s} vs r: slope {sl:9.3f} per m, r={rr:+.2f}, p={pp:.3g} | predicted at r=0.117: {ic+sl*0.117:.3f}, at r=0.072: {ic+sl*0.072:.3f}")
    sl2, ic2, rr2, pp2, _ = stats.linregress(np.log(r_tr), np.log(v_)); print(f"      log-log exponent {sl2:+.2f} (r={rr2:+.2f})   [speed-limited: rate ~ r^-1, duration ~ r^+1; force-limited: opposite sign]")
# terciles
qs_ = np.quantile(r_tr, [0, 1/3, 2/3, 1])
for k_ in range(3):
    mk = (r_tr >= qs_[k_]) & (r_tr <= qs_[k_ + 1])
    print(f"  r tercile [{qs_[k_]:.3f},{qs_[k_+1]:.3f}] n={mk.sum()} duration {tm_tr[ok, 0][mk].mean():.1f} rate {tm_tr[ok, 4][mk].mean()*1e3:.1f} mrad/step y {tm_tr[ok, 2][mk].mean()*1e3:.1f} z {tm_tr[ok, 3][mk].mean()*1e3:.1f}")
print("TARGET episodes reaching 1.1 rad:")
for i in range(20):
    if not np.isnan(tm_tg[i, 0]):
        print(f"  ep{i:2d} suc={int(suc_tg[i])} duration {tm_tg[i,0]:.0f} r={0.125+tm_tg[i,1]:.3f} y={tm_tg[i,2]*1e3:.1f} z={tm_tg[i,3]*1e3:.1f} rate {tm_tg[i,4]*1e3:.1f} mrad/step | train same ep: duration {tm_tr[i,0]:.0f} r={0.125+tm_tr[i,1]:.3f}")
# rate as function of q within train (is it slowing with q? force-limited by spring would slow)
dq = np.diff(obs_trn[:, :, 13], axis=1)
for lo_, hi_ in [(0.1, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.1), (1.1, 1.3), (1.3, 1.5)]:
    mk = (qtr > lo_) & (qtr < hi_) & suc_tr[:, None]
    print(f"  train q in [{lo_},{hi_}): mean dq/step {dq[mk].mean()*1e3:.1f} mrad (n={mk.sum()}) | target: ", end='')
    mk2 = (qtg > lo_) & (qtg < hi_) & (np.arange(499)[None, :] < 200); dq2 = np.diff(obs_tg[:, :, 13], axis=1)
    print(f"{dq2[mk2].mean()*1e3:.1f} mrad (n={mk2.sum()})")
```