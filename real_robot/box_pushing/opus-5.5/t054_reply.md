HYPOTHESIS: The main cause is the target controller's ±0.15 per-component velocity cap (half of the trained range), which distorts the direction and curvature of the policy's base commands and halves their speed. The real Spot's slower lateral response adds to it. Lower body height, level body and box tilt are physical differences the network cannot sense or act on.

The deadband check shows Spot executes small commands without a hard deadband. Steady-state gains are about 0.9-1.0 down to 0.04 m/s and drop to about 0.5-0.8 only below 0.04 m/s in vx, so Fix A's halving of small commands carries little risk. As a consistency check of the mechanism, I will test across the 16 target rollouts whether the cap's direction distortion relates to the outcome. The quantities are the mean executed-vs-intended direction error (original policy under the cap), the fraction of steps with more than 10° error, and the orbit-radius distortion, set against success within 60 s and time to SUCCESS. With n = 16 this can only be weak, correlational support. If the three successes (rollouts 4, 7, 14) show clearly lower distortion than the failures, it supports the mechanism. If there is no relation, distortion is at most one of several contributors and I should temper my expectations for Fix A.

```python
rows=[]
for k in range(16):
    n=int(tg['length'][k]); a=tg['actions'][k,:n]
    intended=0.3*np.clip(a[:,:3],-1,1); ex=np.clip(intended,-0.15,0.15)
    u=intended/0.3; v=ex/0.3; mu=np.linalg.norm(u,axis=1)>0.1
    cos=(u*v).sum(1)/(np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1)+1e-9); ang=np.rad2deg(np.arccos(np.clip(cos,-1,1)))[mu]
    m2=(np.abs(intended[:,1])>0.05)&(np.abs(intended[:,2])>0.05)
    rr=(np.abs(ex[m2,1])/np.abs(ex[m2,2]))/(np.abs(intended[m2,1])/np.abs(intended[m2,2]))
    first30=np.arange(n)<int(30/0.0209)
    rows.append(dict(k=k, succ60=bool(tg['success'][k] and tg['success_time'][k]<=60), t_succ=tg['success_time'][k], dir_err=ang.mean().round(2), frac_gt10=(ang>10).mean().round(3),
                     orbit_dist=np.abs(np.log(rr)).mean().round(3), dir_err_first30s=np.rad2deg(np.arccos(np.clip(cos,-1,1)))[mu&first30].mean().round(2),
                     train_succ_t=tr['success_time'][k]))
df=pd.DataFrame(rows); print(df.to_string())
print(df.groupby('succ60')[['dir_err','frac_gt10','orbit_dist','dir_err_first30s']].mean().round(3))
from scipy.stats import spearmanr
ts=np.where(np.isnan(df.t_succ),1e3,df.t_succ)
print('spearman(dir_err_first30s, time to success)', spearmanr(df.dir_err_first30s, ts))
```