HYPOTHESIS: In the target environment the handle lever is about 45 mm shorter (tip ends ~20 mm before the handle site instead of 25 mm beyond it), so the policy, which aims its palm and fingers at the handle site, only catches the lever tip, slips off at about 0.8-1.0 rad of handle turn, and the latch never releases.

The hook is fine where it is needed: in the pull phase the predicted finger overlap under V4 is 23/32/39 mm (min/5%/median) against 17/28/36 in training, and in the hold phase 18/23/33 against 16/26/33; only the early and late turn are 5-7 mm short, and there the palm, not the finger, carries the load. I also considered a variant that would keep the training-environment behaviour (cross at the usual place, then sweep 45 mm further inward) by scaling the along-lever coordinate about the crossing point instead of translating it. I rejected it on the numbers: a scale factor of about 0.5 doubles the natural scatter of the press point (which spans -20 to +12 mm with door yaw), so the outermost cases would land outside the short lever and the innermost would hit the handle base; a first-layer linear edit cannot gate the shift by task phase. So the translation V4 stays. One more check on the jam failure mode seen in training (hand too low in the approach): I will compute the minimum approach height per episode for the V4-mapped true trajectories, including the five training episodes that jammed, to confirm the edit does not push any episode toward the jam threshold of about -16.5 mm.

```python
loc_true4 = np.stack([eef_local(D_true4, i) for i in range(100)])
def min_z_generic(loc_, obs_, i):
    o = obs_[i]; mk = (loc_[i, :, 1] > -0.045) & (np.abs(o[:, 13]) < 0.1) & (np.arange(500) < 120)
    return loc_[i, mk, 2].min() * 1e3 if mk.any() else np.nan
mz_true = np.array([min_z_generic(loc_true4, D_true4['obs'], i) for i in range(100)])
print("min hand height (handle frame z, mm) during approach, |q|<0.1, within 45 mm of the lever plane")
print("  TRAIN successes: mean %.1f sd %.1f min %.1f 5%% %.1f | TRAIN failures: %s" % (np.nanmean(mz[suc_tr]), np.nanstd(mz[suc_tr]), np.nanmin(mz[suc_tr]), np.nanpercentile(mz[suc_tr], 5), np.round(mz[~suc_tr], 1)))
print("  V4-mapped (same episodes): successes mean %.1f sd %.1f min %.1f 5%% %.1f | the 6 train-failure episodes mapped: %s" % (np.nanmean(mz_true[suc_tr]), np.nanstd(mz_true[suc_tr]), np.nanmin(mz_true[suc_tr]), np.nanpercentile(mz_true[suc_tr], 5), np.round(mz_true[~suc_tr], 1)))
print("  shift of min height due to the mapping: mean %.1f sd %.1f (range %.1f..%.1f)" % (np.nanmean(mz_true - mz), np.nanstd(mz_true - mz), np.nanmin(mz_true - mz), np.nanmax(mz_true - mz)))
# position of the mapped hand relative to the ideal -45 mm shift during the crossing window (t_cross-8 .. t_cross+12), per episode
dev = []
for e_i, t_i in zip(S_.ep.astype(int).values, S_.t.astype(int).values):
    w_ = slice(max(0, t_i - 8), t_i + 12)
    d_ = (loc_true4[e_i, w_] - loc_tr[e_i, w_]) * 1e3
    dev.append(d_.mean(0))
dev = np.array(dev)
print("mapped-minus-habitual hand position in the crossing window: along %.1f sd %.1f (range %.1f..%.1f) | normal %.1f sd %.1f (range %.1f..%.1f) | up %.1f sd %.1f (range %.1f..%.1f)" % (
    dev[:, 0].mean(), dev[:, 0].std(), dev[:, 0].min(), dev[:, 0].max(), dev[:, 1].mean(), dev[:, 1].std(), dev[:, 1].min(), dev[:, 1].max(), dev[:, 2].mean(), dev[:, 2].std(), dev[:, 2].min(), dev[:, 2].max()))
# palm bottom height relative to lever top at crossing: train (top +20) vs target under V4 (top assumed +14)
zc_tr = np.array([loc_tr[e_i, t_i, 2] for e_i, t_i in zip(S_.ep.astype(int).values, S_.t.astype(int).values)]) * 1e3
zc_v4 = np.array([loc_true4[e_i, t_i, 2] for e_i, t_i in zip(S_.ep.astype(int).values, S_.t.astype(int).values)]) * 1e3
print("palm bottom (hand z + 31 mm) minus lever top at crossing: TRAIN (top +20): mean %.1f min %.1f | TARGET under V4 (top +14): mean %.1f min %.1f; (if top were +20: mean %.1f min %.1f)" % (
    (zc_tr + 31 - 20).mean(), (zc_tr + 31 - 20).min(), (zc_v4 + 31 - 14).mean(), (zc_v4 + 31 - 14).min(), (zc_v4 + 31 - 20).mean(), (zc_v4 + 31 - 20).min()))
```