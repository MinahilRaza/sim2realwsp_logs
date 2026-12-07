HYPOTHESIS: the target cube is physically heavier (extra downward load at the hand while holding), a systematic effect seen in the hold-phase actions and creep, on top of which grasp outcomes at the first attempt (premature closing, grasping too high) are partly chaotic and sensitive.

Individual twin divergences are partly chaotic: float differences of about 1e-7 grow to about 1e-3 right after the cube settles on the table (step 5-7), so single-episode comparisons mix real effects with noise. Systematic signals must therefore be tested for consistency across episodes. I'll check, per episode, the hold-phase mean action shift between target and training twin (joints 1, 3, 5 and the others) with its standard error, and calibrate it using cube-size-driven mass variation in the 100 training episodes (mass is proportional to half-size cubed, a 33% range) to see whether the target shift corresponds to a larger load.

```python
# per-episode hold-phase mean actions, steps 200..499, where lifted >95% of time in both
ok_eps = [e for e in range(20) if tr['is_success'][e,200:].mean()>0.95 and tg['is_success'][e,200:].mean()>0.95]
print('n matched held eps', len(ok_eps))
Dm = np.array([A_tg[e,200:,:7].mean(0)-A_tr[e,200:,:7].mean(0) for e in ok_eps])
print('mean shift per joint (tg - tr):', Dm.mean(0).round(4))
print('std err                       :', (Dm.std(0,ddof=1)/np.sqrt(len(ok_eps))).round(4))
print('t-stat                        :', (Dm.mean(0)/(Dm.std(0,ddof=1)/np.sqrt(len(ok_eps)))).round(1))
print('frac eps with positive shift  :', (Dm>0).mean(0).round(2))
# mass calibration within train: regress hold-phase mean action on cube volume and eef position
rows=[]
for e in range(100):
    if tr['is_success'][e,200:].mean()>0.95:
        o=tr['obs'][e,200:]; a=tr['actions'][e,200:,:7]
        half = np.median(tr['obs'][e,50:80,2])-0.8
        rows.append(np.concatenate([[half**3*1e6], o[:,45:48].mean(0), a.mean(0)]))
R = np.array(rows); print('n train held eps', len(R))
Xc = np.column_stack([R[:,0], R[:,1:4], np.ones(len(R))])
for j in [1,3,5]:
    y=R[:,4+j]; c,res,rk,sv=np.linalg.lstsq(Xc,y,rcond=None)
    pred=Xc@c; s2=((y-pred)**2).sum()/(len(y)-5); cov=s2*np.linalg.inv(Xc.T@Xc)
    print('joint',j,'slope per 1e-6 m^3 vol (cube vol %.0f..%.0f):'%(R[:,0].min(),R[:,0].max()), c[0].round(5),'+-',np.sqrt(cov[0,0]).round(5), ' mean action',y.mean().round(4),' target shift',Dm.mean(0)[j].round(4))
print('half-size mean', np.cbrt(R[:,0]*1e-6).mean().round(4))
```