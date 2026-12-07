HYPOTHESIS: The target carton is shorter in the vertical direction only (top about 3.7 cm lower in the world), and the policy's approach is a ballistic forward-and-down glide whose close is timed for the tall carton, so on the short carton the first close lands at the top edge and pinches or tips it unless it misses cleanly and a retry lands lower.

The hover is safe under the stronger gate. The weight change itself alters the hover command by under 0.1 mm per step. The open-finger readings add a consistent bias of about 2.5 mm per step, and against the hover's own restoring stiffness (all eigenvalues negative) this predicts an equilibrium shift of 2.2-2.8 cm. At 14-27 cm from the carton that cannot affect success, so I will not add a start-bin condition. One thing I have not yet understood is the hand tilt, which is clearly higher in failures (about 40 degrees) than in successes (about 27 degrees) in both environments. If the tilt is set by where the carton stands, the gate must work for steeply tilted hands as well. If instead the hand rights itself as it dives, a longer dive helps by itself. I will check how the tilt evolves over the last steps before contact, and whether the tilt at contact matches between matched training and target episodes and tracks the carton's position in the bin.

```python
rows=[]
for name,d in (('train',tr),('target',tg)):
    for e in range(d['obs'].shape[0]):
        fm = first_move(d,e)
        if fm<40: continue
        o = d['obs'][e].astype(np.float64)
        _,_,tl_,_ = horiz_geom(o[[max(fm-30,21), fm-15, fm-8, fm-1]])
        rows.append((name,int(d['seed'][e]),bool(d['success'][e]),fm,o[5,7],o[5,8],*tl_, o[fm-1,51]))
Tt = pd.DataFrame(rows, columns=['env','seed','succ','fm','cx','cy','tilt_m30','tilt_m15','tilt_m8','tilt_m1','eefz'])
print('tilt evolution before first contact (mean deg):'); print(Tt.groupby(['env','succ'])[['tilt_m30','tilt_m15','tilt_m8','tilt_m1']].mean().round(1).to_string())
mt = Tt[Tt.env=='target'].merge(Tt[Tt.env=='train'], on='seed', suffixes=('_tg','_tr'))
print('matched seeds: corr(tilt at contact train, target) = %.2f'%np.corrcoef(mt.tilt_m1_tg, mt.tilt_m1_tr)[0,1])
print(mt[['seed','succ_tg','succ_tr','cx_tg','cy_tg','tilt_m15_tg','tilt_m1_tg','tilt_m15_tr','tilt_m1_tr','fm_tg','fm_tr']].round(3).sort_values('tilt_m1_tg').to_string())
A_ = Tt[Tt.env=='train']
Xr = np.c_[np.ones(len(A_)), A_.cx, A_.cy]; coef,*_ = np.linalg.lstsq(Xr, A_.tilt_m1, rcond=None)
pred = Xr@coef; print('train: tilt at contact ~ %.1f %+.1f*x %+.1f*y, R2 %.2f'%(coef[0],coef[1],coef[2], 1-((A_.tilt_m1-pred)**2).sum()/((A_.tilt_m1-A_.tilt_m1.mean())**2).sum()))
A_ = A_.assign(tb=pd.cut(A_.tilt_m1,[0,20,30,40,50,90])); print(A_.groupby('tb',observed=True).succ.agg(['mean','count']).round(2).to_string())
```