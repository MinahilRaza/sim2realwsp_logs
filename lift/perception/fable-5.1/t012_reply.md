HYPOTHESIS: the target environment corrupts only the cube-position sensor (+1.00 cm x-bias, 3 mm white noise); the bias shifts the policy's grasp 1 cm in −x of its learned set point, where grasps become edge/diagonal and slip, while the noise adds zero-mean command jitter that the slow (kp = 50) joint controller largely filters.

All nine training failures are also "lifted then slipped" cases, several with narrow finger engagement (finger qpos 0.010–0.013, i.e. edge/diagonal grasps), so the policy's grasp is intrinsically marginal in some initial states and the 1 cm bias pushes more cases over the edge. The noise sensitivity is almost entirely carried by the g2c_y input (3 mm → a[2] rms 0.22), because its normalisation std is only 8.4 mm; the jitter is white and well above the controller bandwidth, so I expect little physical effect, and I will not touch that pathway unless evidence says otherwise. To judge whether grasp quality depends on the hold-phase x-offset in a way that would justify a slightly larger set-point shift, I now relate, over all 100 training episodes, the observed hold offset (x, y, z) and finger width to success and hold duration.

```python
rows=[]
for e in range(100):
    S = tr['is_success'][e]; idx = np.where(S)[0]
    if len(idx)<20: rows.append((e, np.nan, np.nan, np.nan, np.nan, len(idx), int(tr['success'][e]))); continue
    t0=idx[0]+10; t1=min(idx[0]+40, idx[-1])
    g = obs_tr[e,t0:t1,7:10].mean(axis=0); f=obs_tr[e,t0:t1,56].mean()
    rows.append((e,g[0],g[1],g[2],f,len(idx),int(tr['success'][e])))
df = pd.DataFrame(rows, columns=['ep','gx','gy','gz','finger','nlift','succ'])
print(df.describe().round(4))
print('corr gx vs finger:', df[['gx','gy','gz','finger','nlift']].corr().round(2))
print('bins of gx:')
df['gxbin']=pd.cut(df.gx,[-0.04,-0.02,-0.015,-0.01,-0.005,0,0.005,0.01,0.02])
print(df.groupby('gxbin',observed=True).agg(n=('ep','size'), succ=('succ','mean'), finger=('finger','mean'), nlift=('nlift','mean')).round(3))
print('bad grasps (finger<0.017):'); print(df[df.finger<0.017].round(4))
# same for target (observed gx; true = gx-0.01)
rows=[]
for e in range(20):
    S = tg['is_success'][e]; idx=np.where(S)[0]; t0=idx[0]+10; t1=min(idx[0]+40, idx[-1])
    g=obs_tg[e,t0:t1,7:10].mean(axis=0); f=obs_tg[e,t0:t1,56].mean(); rows.append((e,g[0]-0.01,g[1],g[2],f,len(idx),int(tg['success'][e])))
dft=pd.DataFrame(rows,columns=['ep','gx_true','gy','gz','finger','nlift','succ']); print(dft.round(4).to_string())
```