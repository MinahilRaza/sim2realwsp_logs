HYPOTHESIS: The policy uses robot0's finger velocity as its "still closing, do not lift" signal; in the target environment robot0's gripper slews at half rate, so the signal is half as strong, robot0's arm lifts before the fingers have clamped handle0, giving a missed or misplaced grip that later slips or forces a slow re-grasp.

The 14 of 96 arrival states that keep a positive lift command under ×2 (+5 to +15 mm/step) are not marked by any single feature (robot1's state, tilt and handle offset are similar to the rest); they are simply where the trained gate is weakest, and ×3 would push them to about zero. Whether such a mild residual drive matters depends on how sensitive the grasp is to the hand rising during closing. I can estimate that from the recorded target episodes: for each first grasp attempt, measure how far robot0's hand rose between its lowest point and the moment the fingers stopped, and relate it to whether a two-pad grasp formed and to the final outcome. If a few millimetres of early rise already spoil the grasp, I should add margin beyond ×2; if only centimetre-scale rises do, the calibrated ×2 is enough.

```python
def first_attempt(O, P, c0, e, full0):
    f0=full0[e]
    if f0<=0: return None
    gap=(O[e,:,65]-O[e,:,66]); v=O[e,:,67]
    # closing start
    idx=np.where(c0[e,:f0]<=-0.999)[0]; ts=int(idx[-1])+1 if len(idx) else 0
    # finger stop: first step after ts+3 where |v|<0.004 and gap<0.06  (stopped on something or fully closed)
    t_stop=None
    for t in range(ts+3, min(ts+60,499)):
        if abs(v[t])<0.004 and gap[t]<0.06: t_stop=t; break
    if t_stop is None: return None
    zmin=O[e,ts:t_stop+1,56].min(); tmin=ts+int(np.argmin(O[e,ts:t_stop+1,56]))
    rise=(O[e,t_stop,56]-zmin)*1000
    g_within=bool(P[e,t_stop-2:t_stop+6,2].any())
    return dict(ts=ts,t_stop=t_stop,dur=t_stop-ts,c0_stop=round(float(c0[e,t_stop-1]),1),gap_stop=round(gap[t_stop]*1000,1),rise_mm=round(rise,1),d0z_stop=round(O[e,t_stop,15]*1000,1),grasp0_formed=g_within, hold_frac=round(P[e,t_stop:t_stop+60,2].mean(),2))
rows=[]
for e in range(20):
    r=first_attempt(obs_tg,ph_tg,c0_tg,e,full0_tg)
    if r: rows.append(dict(seed=seeds[e],succ=int(tg['success'][e]),train_succ=int(tr['success'][seeds[e]]),**r))
dft=pd.DataFrame(rows); print(dft.to_string())
rows=[]
for e in range(100):
    r=first_attempt(obs_tr,ph_tr,c0_tr,e,full0_tr)
    if r: rows.append(dict(ep=e,succ=int(tr['success'][e]),**r))
dfr=pd.DataFrame(rows)
print('TRAIN first attempts: n',len(dfr),'rise_mm quantiles',dfr.rise_mm.quantile([.1,.5,.9,.95,1]).round(1).values,'grasp formed',dfr.grasp0_formed.mean().round(2),'dur median',dfr.dur.median(), 'c0_stop median', dfr.c0_stop.median())
print('TRAIN: by rise bin -> grasp formed / success')
dfr['bin']=pd.cut(dfr.rise_mm,[-1,1,3,6,12,100]); print(dfr.groupby('bin',observed=True).agg(n=('succ','size'),grasp=('grasp0_formed','mean'),hold=('hold_frac','mean'),succ=('succ','mean')).round(2))
dft['bin']=pd.cut(dft.rise_mm,[-1,1,3,6,12,100]); print('TARGET'); print(dft.groupby('bin',observed=True).agg(n=('succ','size'),grasp=('grasp0_formed','mean'),hold=('hold_frac','mean'),succ=('succ','mean')).round(2))
```