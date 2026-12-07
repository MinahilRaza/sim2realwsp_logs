HYPOTHESIS: The target carton is shorter in the vertical direction only (top about 3.7 cm lower in the world), and the policy's ballistic approach closes at a height timed for the tall carton, so on the short carton the first touch comes at the top edge and tips or pinches it; far cartons, where the hand arrives steeply tilted, are hit hardest.

The velocity scan shows the open-handed dive is self-stabilising. At 80% and 60% of the recorded joint speed the downward command grows (from -14 to about -17 mm per step), and the lift reflex only takes over below roughly 30% of the recorded speed. So the gated descent should settle near 85% of the recorded dive speed, well away from a premature lift, and the edited gripper stays firmly open through all of it. One more piece of the path needs checking: how much forward travel accumulates when the descent to the release height is long, as it is for cartons near the robot, where the policy starts closing 10-14 cm above the origin. I will tabulate, per episode, the height and forward offset where the policy first wants to close, the same at first contact, and the recorded forward-per-down slope in between. From these I can predict the forward offset at the gate's release height and compare it with the offsets at which recorded grasps succeed.

```python
rows=[]
for name,d,rel_h in (('train',tr,0.058),('target',tg,0.041)):
    for e in range(d['obs'].shape[0]):
        fm = first_move(d,e)
        if fm<40: continue
        o = d['obs'][e].astype(np.float64); r0 = raw_out(Worig, o)[:,7]
        h = o[:,51]-o[:,9]; sf, sd, tl_, f = horiz_geom(o)
        cand = np.where((r0>0)&(np.arange(500)>max(21,fm-45))&(np.arange(500)<fm))[0]
        if len(cand)==0: continue
        t0 = cand[0]
        slope_rec = (sf[t0]-sf[fm-1])/max(h[t0]-h[fm-1],1e-4)
        # predicted forward offset at the gate release height: recorded slope down to recorded contact height is NOT used; use open-finger field ratio 0.34 with restoring decay 0.22 per step equivalent -> simple bound: travel = 0.34*dh
        dh = max(h[t0]-rel_h, 0); pred = sf[t0] - 0.34*dh
        rows.append((name,int(d['seed'][e]),bool(d['success'][e]),t0,fm,h[t0],sf[t0],h[fm-1],sf[fm-1],slope_rec,pred,tl_[fm-1]))
Fw = pd.DataFrame(rows, columns=['env','seed','succ','t_trig','fm','h_trig','fwd_trig','h_fm','fwd_fm','rec_slope','pred_fwd_at_release','tilt'])
print(Fw[Fw.env=='target'].round(3).sort_values('tilt').to_string())
for env in ('train','target'):
    A_ = Fw[Fw.env==env]
    print(env, 'trigger: h mean %.3f (5-95%%: %.3f-%.3f), fwd mean %+.3f (5-95%%: %+.3f..%+.3f) | recorded slope fwd/down median %.2f | predicted fwd at release: mean %+.3f, 5-95%%: %+.3f..%+.3f'%(
        A_.h_trig.mean(), *np.quantile(A_.h_trig,[.05,.95]), A_.fwd_trig.mean(), *np.quantile(A_.fwd_trig,[.05,.95]), A_.rec_slope.median(), A_.pred_fwd_at_release.mean(), *np.quantile(A_.pred_fwd_at_release,[.05,.95])))
S_ = Fw[(Fw.env=='train')&Fw.succ]; print('train successes: fwd offset at first contact 5-95%%: %+.3f..%+.3f'%tuple(np.quantile(S_.fwd_fm,[.05,.95])))
```