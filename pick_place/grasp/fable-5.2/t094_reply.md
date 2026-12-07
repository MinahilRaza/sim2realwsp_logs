HYPOTHESIS: The target environment's gripper actuates about 3x slower (finger closing/opening ~2 mm/step instead of ~7), so the fingers are still 15-25 mm too wide when the arm starts its timed lift (no grasp, carton tipped) and the release finishes ~13 steps late (carton carried past the compartment edge).

The closing-drive traces show real spread between episodes: the median drive crosses zero about 16 steps before reversal, but the lowest tenth stays near -1.0 until 20 steps before and only crosses about 9 steps before (seeds 0 and 18 are of this kind), so a constant +0.7 helps those episodes least. The last table also showed that the gap at the reversal step does not separate recorded target successes from failures cleanly (successes had gaps of 6-21 mm, and seed 10 failed with 1.8 mm), and that successful target grasps were registered 3-18 steps after the reversal. So I need a better empirical criterion for what the target environment tolerates before fixing the offset size. For every recorded target episode I will measure when the fingers actually reached the carton width relative to the reversal, and how far the hand had risen and shifted by then, and compare held and failed grasps. That gives a data-based tolerance (the latest finger arrival and hand rise that still held) against which to judge the replayed edit.

```python
rows = []
for e, s_ in enumerate(tgD['seed']):
    s_ = int(s_); trv = int(ls_all[(False, s_)]); o = tgD['obs'][e]; w = tgD['width'][e]
    etr = int(np.where(trD['seed'] == s_)[0][0]); tg_tr = int(pfs_tr[etr, 1]); gw_tr = trD['width'][etr, tg_tr+2] if tg_tr >= 0 else np.nan
    tgr = int(pfs_tg[e, 1]); gw_tg = w[tgr+2] if tgr >= 0 else np.nan
    gw_ = gw_tr if not np.isnan(gw_tr) else 46.0
    ez = o[:, 51]; tlow = int(np.argmin(ez[max(trv-10, 0):trv+6])) + max(trv-10, 0)
    # arrival: first step at/after trv-25 where the opening has come within 2 mm of the grasp opening
    hit = np.where(w[trv-25:trv+60] <= gw_ + 2.0)[0]; tarr = trv - 25 + int(hit[0]) if len(hit) else None
    # sustained close: start of the unbroken run of close cmds that contains the reversal (recorded actions)
    a7r = tgD['PRE'][e, :, 7]; t = trv
    while t > 0 and a7r[t-1] > 0: t -= 1
    lead = trv - t
    # carton tilt (deg) max in the 40 steps after reversal, and hand rise at arrival
    q = o[:, 10:14]; tilt = np.degrees(np.arccos(np.clip(1 - 2*(q[:, 0]**2 + q[:, 1]**2), -1, 1)))
    rows.append(dict(seed=s_, succ=int(succ_tg[e]), grasp=tgr, lift=int(pfs_tg[e, 2]), trev=trv, lead=lead, w_rev=w[trv], gw_train=gw_tr, gw_target=gw_tg,
                     arr_rel=(tarr - trv) if tarr is not None else np.nan, rise_arr_mm=(ez[tarr]-ez[tlow])*1000 if tarr is not None else np.nan,
                     shift_arr_mm=np.linalg.norm(o[tarr, 49:51]-o[tlow, 49:51])*1000 if tarr is not None else np.nan,
                     rise5=(ez[trv+5]-ez[tlow])*1000, rise10=(ez[trv+10]-ez[tlow])*1000, rise15=(ez[trv+15]-ez[tlow])*1000,
                     site_above_centre_mm=(ez[tlow]-o[tlow, 9])*1000, tilt_max40=tilt[trv:trv+40].max(), grasp_rel=(tgr-trv) if tgr >= 0 else np.nan))
tabA = pd.DataFrame(rows)
print(tabA.round(1).to_string())
```