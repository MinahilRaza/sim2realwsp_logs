HYPOTHESIS: The target carton is shorter in the vertical direction only (top about 3.7 cm lower in the world), and the policy's ballistic approach closes at a height timed for the tall carton, so on the short carton the first touch comes at the top edge and tips or pinches it; far cartons, where the trigger comes late and low, are hit hardest.

The roll-aware variant R2 releases where the physical argument says it should. The grip site is about 1.3 cm below the top for near target cartons (close fraction 0.33 at 1.2 cm, 0.72 at 1.4 cm) and about 1.85-2.0 cm for far ones (0.43 at 1.8 cm, 0.73 at 2.0 cm), against a uniform 1.65-1.75 cm for the saved gate. Holds and arm changes are the same as before. I now think the shallower near release matters for timing as well as clearance. From fully open the fingers need about five to six steps to reach the carton, and the hand sinks about 0.3 cm per step. With the lower stop at 2.0-3.0 cm below the top, a release at 1.3 cm lets the fingers arrive as the hand reaches the stop, as in the recorded successes where first contact at the stop came with a gap of 5.8-6.6 cm and the grasp formed a step later. A release at 1.65 cm with an overshoot-raised stop could leave the fingers still wide when the hand stalls and the lift reflex starts. Before switching, I want to see which hand orientations occur whenever the hand is near an upright carton on the floor, including retries after a first contact, so that the roll term cannot push the release somewhere unintended. I will also redo the per-episode check for R2.

```python
def near_upright_states(d, pre_only=None):
    X=[]; flag=[]
    for e in range(d['obs'].shape[0]):
        fm = first_move(d,e); o = d['obs'][e].astype(np.float64)
        h = o[:,51]-o[:,9]; tilt_c = quat_tilt(o[:,10:14]); m = o[:,9]-0.8
        sf, sd, tl_, f = horiz_geom(o)
        ok = (np.arange(500)>20)&(tilt_c<10)&(m<0.09)&(h<0.10)&(h>0.0)&(np.abs(sf)<0.05)&(np.abs(sd)<0.05)&(o[:,8]<0.0)
        X.append(o[ok]); flag.append((np.arange(500)[ok] < fm))
    return np.concatenate(X), np.concatenate(flag)
for name,d,top in (('TRAIN',tr,0.0749),('TARGET',tg,0.0578)):
    X, pre = near_upright_states(d)
    yl = yaxz_lin(X); ye = yaxz_exact(X)
    print(name, 'hand within 10 cm above an upright carton in the start bin: n %d (before first contact %d, after %d)'%(len(X), pre.sum(), (~pre).sum()))
    for lab_,mk in (('before first contact',pre),('after first contact (retries)',~pre)):
        if mk.sum()==0: continue
        rel = (0.0058 + 0.0015 - 0.035*yl[mk])*100
        print('   %-30s linear roll estimate quantiles 1,25,50,75,99: %s | exact: %s | implied release depth below top (cm) 1-99%%: %.2f..%.2f'%(lab_, np.round(np.quantile(yl[mk],[.01,.25,.5,.75,.99]),2), np.round(np.quantile(ye[mk],[.01,.25,.5,.75,.99]),2), np.quantile(rel,.01), np.quantile(rel,.99)))
rows=[]
for e,s in enumerate(seeds):
    o = tg['obs'][e].astype(np.float64); fm = first_move(tg,e); h = o[:,51]-o[:,9]
    r0 = raw_out(Worig, o)[:,7]; r3 = raw_out(C3, o)[:,7]; rr = raw_out(R2, o)[:,7]
    pre = (np.arange(500)<fm)&(np.arange(500)>20)
    i3 = np.where((r3>0)&pre)[0]; ir = np.where((rr>0)&pre)[0]
    rows.append((s, bool(tg['success'][e]), round(float(horiz_geom(o[fm-1:fm])[2][0]),1), round(float(yaxz_lin(o[fm-1:fm])[0]),2), (0.0578-h[fm-1])*100, int(((r0>0)&pre).sum()), len(i3), len(ir), (0.0578-h[i3[0]])*100 if len(i3) else np.nan, (0.0578-h[ir[0]])*100 if len(ir) else np.nan))
print(pd.DataFrame(rows, columns=['seed','succ','tilt','roll_lin','first_touch_below_top_cm','close_steps_orig','close_steps_C3','close_steps_R2','first_close_below_top_C3','first_close_below_top_R2']).round(2).sort_values('tilt').to_string())
```