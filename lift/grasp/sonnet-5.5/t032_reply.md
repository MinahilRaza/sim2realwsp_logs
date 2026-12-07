HYPOTHESIS: the decisive variable is the cube's offset from the pad centre along the pad width (g2c x): gravity on the cube acts as a torque about the pinch axis proportional to mass times this offset, so a heavier cube tilts and rotates out of off-centre grasps.

The previous cell failed on a pandas join (my formatting bug: a MultiIndex column frame joined to a plain series), not on the analysis itself. I'll redo the same grouping with a single aggregation, with no multi-level columns. The check is the same: tilt, later drops and success as a function of hold-phase g2c x for training and target episodes.

```python
rows=[]
for name,d,E in [('tr',tr,100),('tg',tg,20)]:
    for e in range(E):
        s=d['is_success'][e].astype(int)
        if not s.any(): continue
        tl=int(np.argmax(s)); t=min(tl+30,499)
        o=d['obs'][e]
        seg=slice(t, min(t+60,500))
        rows.append(dict(env=name,ep=e,x=o[t,7]*1000,y=o[t,8]*1000,z=o[t,9]*1000,tilt=tilt_deg(o[t,3:7]),tilt_mean=tilt_deg(o[seg,3:7]).mean(),
                         gap=(o[t,56]-o[t,57])*1000, drop_later=int(((s[t:-1]==1)&(s[t+1:]==0)).sum()>0), succ=int(d['success'][e])))
H=pd.DataFrame(rows)
H['xbin']=pd.cut(H.x,[-40,-24,-18,-12,-6,0,6,12,25])
def summ(df):
    g=df.groupby('xbin',observed=True)
    out=g[['tilt_mean','drop_later','succ']].mean().round(2)
    out['n']=g.size()
    return out
print('TRAIN'); print(summ(H[H.env=='tr']))
print('TARGET'); print(summ(H[H.env=='tg']))
Htr=H[H.env=='tr']
print('corr(|x-x0|, tilt_mean):', {x0: round(float(np.corrcoef(np.abs(Htr.x-x0), Htr.tilt_mean)[0,1]),2) for x0 in [-10,0,5,10]})
print('corr(|x-x0|, drop_later):', {x0: round(float(np.corrcoef(np.abs(Htr.x-x0), Htr.drop_later)[0,1]),2) for x0 in [-10,0,5,10]})
print(H[H.env=='tg'].sort_values('tilt_mean',ascending=False).head(5)[['ep','x','z','tilt_mean','drop_later','succ']].round(1))
```