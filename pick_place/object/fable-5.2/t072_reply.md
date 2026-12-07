HYPOTHESIS: The target carton is shorter in the vertical direction only (top about 3.7 cm lower in the world), and the policy's ballistic approach closes at a height timed for the tall carton, so on the short carton the first touch comes at the top edge and tips or pinches it; far cartons, where the trigger comes late and low, are hit hardest.

The velocity sweep shows the brake needs real finger motion. For near cartons the forward command falls from +6.2 (static) to -2.3 at a closing velocity of 0.02 m/s and -11.9 at 0.04 m/s, while opening velocities saturate near +11. A small flutter (0.01 m/s) leaves the forward push almost unchanged at +5.5; only an amplitude like the recorded cycle (0.04 m/s) cancels it. So a gap-floor variant would help only if its oscillation is large, which I cannot verify offline. For the hold-open gate the picture is now more specific. Near cartons would drift toward about 1.5 cm past the carton while descending, and then the unchanged closing phase applies its own brake (about -10 to -12 mm per step for roughly five steps), pulling the hand back by something under 1 cm before contact. That predicts contact at roughly 0.7 cm past the axis, inside the training success range. To judge how much room there is, I will look at how grasp success in the recordings depends on the forward offset at first contact and at grasp onset, in both environments, especially on the "past the carton" side.

```python
rows=[]
for name,d in (('train',tr),('target',tg)):
    for e in range(d['obs'].shape[0]):
        fm = first_move(d,e)
        if fm<40: continue
        o = d['obs'][e].astype(np.float64); sf, sd, tl_, f = horiz_geom(o); h = o[:,51]-o[:,9]
        g = d['phases'][e][:,1]; t0 = int(np.argmax(g)) if g.any() else -1
        ok_g = (t0>=0) and (t0 < fm+25)
        # did this first grasp attempt lead to lift?
        lifted = bool(d['phases'][e][t0:t0+60,2].any()) if ok_g else False
        rows.append((name,int(d['seed'][e]),bool(d['success'][e]),sf[fm-1],sd[fm-1],tl_[fm-1],h[fm-1], sf[t0+1] if ok_g else np.nan, sd[t0+1] if ok_g else np.nan, ok_g, lifted))
Q = pd.DataFrame(rows, columns=['env','seed','succ','fwd_fm','side_fm','tilt','h_fm','fwd_g','side_g','grasp_soon','lift_soon'])
Qt = Q[Q.env=='train']
for col,bins in (('fwd_fm',[-0.05,-0.015,-0.01,-0.005,0.0,0.005,0.01,0.015,0.05]),('fwd_g',[-0.05,-0.015,-0.01,-0.005,0.0,0.005,0.01,0.015,0.05]),('side_fm',[-0.05,-0.015,-0.01,-0.005,0.0,0.005,0.01,0.05])):
    b = pd.cut(Qt[col], bins)
    print('TRAIN by', col, ': success / lift-soon / count'); print(Qt.groupby(b,observed=True).agg(succ=('succ','mean'), lift=('lift_soon','mean'), n=('succ','size')).round(2).T.to_string())
print('train near cartons (tilt<31): fwd at first contact quantiles 5,25,50,75,95:', np.round(np.quantile(Qt[Qt.tilt<31].fwd_fm,[.05,.25,.5,.75,.95]),4), '| at grasp:', np.round(np.nanquantile(Qt[Qt.tilt<31].fwd_g,[.05,.25,.5,.75,.95]),4))
print('train far cartons (tilt>36):  fwd at first contact quantiles:', np.round(np.quantile(Qt[Qt.tilt>36].fwd_fm,[.05,.25,.5,.75,.95]),4), '| at grasp:', np.round(np.nanquantile(Qt[Qt.tilt>36].fwd_g,[.05,.25,.5,.75,.95]),4))
print(Q[Q.env=='target'][['seed','succ','tilt','fwd_fm','fwd_g','side_fm','side_g']].round(3).sort_values('tilt').to_string())
```