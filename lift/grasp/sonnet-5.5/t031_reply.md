HYPOTHESIS: the decisive variable is the cube's offset from the pad centre along the pad width (g2c x): gravity on the cube acts as a torque about the pinch axis proportional to mass times this offset, so a heavier cube tilts and rotates out of off-centre grasps, which matches the tilt precursors and the expulsion of ep 15.

Bad rates fall as g2c x moves positive (27% for x < -15 mm, 0% above +8 mm), and drops are preceded by tilt growing while the offset is about -27 to -30 mm. If the torque story is right, tilt in the hold phase should be a clear function of g2c x, with a reference offset where tilt is smallest (a pad centre not at the grip site). I'll map hold-phase tilt and drops against g2c x, using the settled state 30 steps after the first lift for all 100 training and 20 target episodes.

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
print(H[H.env=='tr'].groupby('xbin',observed=True)[['tilt','tilt_mean','drop_later','succ']].agg(['mean']).round(2).join(H[H.env=='tr'].groupby('xbin',observed=True).size().rename('n')))
print('target:'); print(H[H.env=='tg'].groupby('xbin',observed=True)[['tilt_mean','drop_later','succ']].mean().round(2).join(H[H.env=='tg'].groupby('xbin',observed=True).size().rename('n')))
# is there a bimodal x distribution? histogram of hold-phase x
print(np.histogram(H[H.env=='tr'].x, bins=[-40,-24,-18,-12,-6,0,6,12,25])[0])
print('corr(|x - x0|, tilt_mean) for x0 in [-10,0,5,10]:', {x0: round(float(np.corrcoef(np.abs(H[H.env=="tr"].x-x0), H[H.env=="tr"].tilt_mean)[0,1]),2) for x0 in [-10,0,5,10]})
print('fail target eps hold-phase info:'); print(H[(H.env=='tg')].sort_values('tilt_mean',ascending=False).head(5)[['ep','x','z','tilt_mean','drop_later','succ']].round(1))
```