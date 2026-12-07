HYPOTHESIS: The target carton is shorter in the vertical direction only (top about 3.7 cm lower in the world), and the policy's ballistic approach closes at a height timed for the tall carton, so on the short carton the first touch comes at the top edge and tips or pinches it; far cartons, where the trigger comes late and low, are hit hardest.

The side-by-side table makes the comparison concrete. On open-fingered dive states above the top zone, the input re-referencing (A) still closes on 99% of target states and only speeds the commanded descent from -16.1 to -17.7 mm per step. The height-reading gain (B) still closes on 97% in the target, weakens the training dive (-14.6 to -6.1) and changes arm actions after placement by 0.65-0.71. The gripper bias (E) lowers closing equally above and at grasp height (0.68 and 0.73) and weakens the hold (0.88 to 0.79). The gate gives 0.00 above the top zone, an unchanged 1.00 (target) and 0.96 (training) at grasp height, an unchanged hold, and an arm change of 0.01; single precision gives identical gripper signs on all 8,572 test states. One geometric risk is left for near cartons. The open-handed descent ends about 1.1-1.4 cm past the carton, which raises the height at which the palm would come to rest on the carton top. If that resting height were above the release height, the fingers would never be allowed to close. My rough geometry puts it near 3.4 cm, against a release at 4.1 cm. I will test that geometry against the recordings by collecting first contacts made with wide-open fingers, which are hand-on-carton touches, and comparing their height below the top with the forward offset and tilt.

```python
def stop_model(fwd_cm, tilt_deg, Lp=3.7):
    th = np.radians(tilt_deg)
    return Lp*np.cos(th) + np.tan(th)*(fwd_cm - 2.5 + Lp*np.sin(th))    # predicted grip-site distance below top (cm) when the palm meets the top's rear edge
rows=[]
for name,d,top in (('train',tr,0.0749),('target',tg,0.0578)):
    for e in range(d['obs'].shape[0]):
        fm = first_move(d,e)
        if fm<40: continue
        o = d['obs'][e].astype(np.float64); sf, sd, tl_, f = horiz_geom(o[fm-1:fm]); gap = o[fm-1,60]-o[fm-1,61]
        h = o[fm-1,51]-o[fm-1,9]
        # was the gripper commanding close in the previous 3 steps?
        closing = d['actions'][e][fm-3:fm,7].mean()
        rows.append((name,int(d['seed'][e]),bool(d['success'][e]),gap,(top-h)*100,sf[0]*100,sd[0]*100,tl_[0],closing,stop_model(sf[0]*100,tl_[0])))
Hs = pd.DataFrame(rows, columns=['env','seed','succ','gap','site_below_top_cm','fwd_cm','side_cm','tilt','close_cmd','model_below_top_cm'])
wide = Hs[Hs.gap>0.064].sort_values(['env','site_below_top_cm'])
print('first contacts made with wide fingers (gap > 6.4 cm):'); print(wide.round(2).to_string())
print('by environment: wide-finger first contacts, site below top (cm): ', wide.groupby('env').site_below_top_cm.describe().round(2).to_string())
# near cartons (tilt<31): how deep below the top does the grip site get at any time before/at grasp, both envs
rows=[]
for name,d,top in (('train',tr,0.0749),('target',tg,0.0578)):
    for e in range(d['obs'].shape[0]):
        o = d['obs'][e].astype(np.float64); tilt_c = quat_tilt(o[:,10:14]); m = o[:,9]-0.8
        h = o[:,51]-o[:,9]; sf, sd, tl_, f = horiz_geom(o)
        ok = (tilt_c<8)&(m<m[5]+0.004)&(np.abs(sf)<0.03)&(np.abs(sd)<0.03)&(np.arange(500)>20)   # carton still upright on the floor, hand over it
        if ok.sum()==0: continue
        i = np.argmin(np.where(ok, h, 9)); rows.append((name,int(d['seed'][e]),(top-h[i])*100, sf[i]*100, tl_[i], o[i,60]-o[i,61]))
Dp = pd.DataFrame(rows, columns=['env','seed','deepest_site_below_top_cm','fwd_cm','tilt','gap'])
print('deepest grip-site position below the carton top while the carton is still upright on the floor: quantiles 50,75,90,95,max'); print(Dp.groupby('env').deepest_site_below_top_cm.quantile([.5,.75,.9,.95,1.0]).unstack().round(2).to_string())
print(Dp[Dp.env=='target'].sort_values('deepest_site_below_top_cm').round(2).tail(8).to_string())
```