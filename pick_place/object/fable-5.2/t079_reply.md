HYPOTHESIS: The target carton is shorter in the vertical direction only (top about 3.7 cm lower in the world), and the policy's ballistic approach closes at a height timed for the tall carton, so on the short carton the first touch comes at the top edge and tips or pinches it; far cartons, where the trigger comes late and low, are hit hardest.

The orientation check clears the roll term. Whenever the hand is within 10 cm above an upright carton in the start bin, before first contact or during retries, the roll estimate stays between about -0.47 and +0.04 in both environments. That puts the implied release between 0.6 and 2.4 cm below the top, with no stray orientations. R2 also blocks every pre-contact close in all ten failed target episodes, and in the successes it passes closes from 1.45-2.4 cm below the top. The best reference for choosing between R2 and the saved gate is the policy's own behaviour on the tall carton. If its final closing phase in training normally starts at a certain depth below the top, and that depth grows with hand roll, then a gate that reproduces that relation for the short carton is restoring the learned timing and not imposing a new one. I will measure, for training episodes and target successes, the grip-site depth below the top at the start of the final closing phase, at first touch and at grasp, split by roll, and compare with the release depths of the two gates.

```python
rows=[]
for name,d,top in (('train',tr,0.0749),('target',tg,0.0578)):
    for e in range(d['obs'].shape[0]):
        fm = first_move(d,e)
        if fm<40: continue
        o = d['obs'][e].astype(np.float64); gap = o[:,60]-o[:,61]; h = o[:,51]-o[:,9]
        # start of the final closing run that ends at first contact
        t = fm-1
        while t>21 and gap[t-1] > gap[t] + 1e-5: t -= 1
        g = d['phases'][e][:,1]; t0 = int(np.argmax(g)) if g.any() else -1
        ok_g = (t0>=0) and (t0<fm+25)
        rows.append((name,int(d['seed'][e]),bool(d['success'][e]), horiz_geom(o[fm-1:fm])[2][0], yaxz_lin(o[t:t+1])[0], (top-h[t])*100, gap[t], fm-t, (top-h[fm-1])*100, gap[fm-1], (top-h[t0+1])*100 if ok_g else np.nan))
CS = pd.DataFrame(rows, columns=['env','seed','succ','tilt','roll','close_start_below_top','gap_at_start','steps_to_touch','first_touch_below_top','gap_at_touch','grasp_below_top'])
A_ = CS[(CS.env=='train')&CS.succ]
A_ = A_.assign(rb=pd.cut(A_.roll,[-0.6,-0.3,-0.2,-0.1,0.1]))
print('TRAIN successes by roll: depth below top (cm) at start of final closing / first touch / grasp; steps between')
print(A_.groupby('rb',observed=True).agg(n=('seed','size'), close_start=('close_start_below_top','median'), cs_q25=('close_start_below_top',lambda x: x.quantile(.25)), cs_q75=('close_start_below_top',lambda x: x.quantile(.75)), gap_start=('gap_at_start','median'), steps=('steps_to_touch','median'), touch=('first_touch_below_top','median'), grasp=('grasp_below_top','median')).round(2).to_string())
B_ = CS[(CS.env=='train')&~CS.succ]
print('TRAIN failures: close start below top median %.2f, first touch %.2f, n %d'%(B_.close_start_below_top.median(), B_.first_touch_below_top.median(), len(B_)))
print('TARGET:'); print(CS[CS.env=='target'].round(2).sort_values('roll').to_string())
print('R2 release depth (cm) at roll -0.05/-0.15/-0.25/-0.35/-0.45:', [round((0.0058+0.0015+0.035*r)*100,2) for r in (0.05,0.15,0.25,0.35,0.45)], '| C3: 1.65-1.75 for all')
```