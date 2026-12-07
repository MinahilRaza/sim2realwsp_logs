HYPOTHESIS: The 1.2x larger target pot raises the handle bar by 2.8 cm. The policy's feedforward early descent (about 4 cm in the first 20 steps) brings the fingers to bar-top height while still 3-5 cm radially inward, so they land on the bar or rim. Its configuration-based height set point is also 2.8 cm too low for the larger pot.

Run 66 compared candidates in the approach model. An upward drive of 0.45-0.6 makes the target's height when coming over the bar training-like: +2.0-3.0 cm for robot0 and +0.7-2.6 cm for robot1, against training's +3.2 / +1.0 cm. The joint-configuration perception shift mostly affects later heights, as expected.

My "clean/land" criterion is poorly calibrated, though: it labels about 40-60% of training approaches as landing, while only 5-10% really got stuck. So I can't yet translate these numbers into success predictions. Since the handle loop and rim geometry relative to the bar is identical in both environments, I can calibrate a stuck predictor on the recorded data from both environments pooled.

Next I'll measure the state at the moment each recorded arm first comes within 3 cm above the bar: radial and lateral offset, finger-axis angle to the radial direction, and vertical and radial velocity. Then I'll see which of these separate arms that got stuck from those that did not. If one or two features separate them consistently in both environments, I can apply that criterion to model-predicted early approach states, where the model is accurate, to rank fixes.

```python
def crossing_features(D, d0, d1):
    rows=[]
    for e in range(D['obs'].shape[0]):
        for r,d in ((0,d0),(1,d1)):
            dd = d[e]; rad = dd[:,1] if r==0 else -dd[:,1]; lat = dd[:,0] if r==0 else -dd[:,0]; z = dd[:,2]
            pre = np.cumsum(D['phases'][e,:,2+r])==0
            idx = np.where((z<0.03)&pre)[0]
            if len(idx)==0: continue
            t = max(idx[0],1)
            Rrel = site_axes_potframe(D, r)[e,t]
            ang = np.degrees(np.arctan2(Rrel[0,1], Rrel[1,1])) % 180; ang = min(ang, 180-ang)   # 0 = finger axis radial
            rows.append(dict(env='tr' if D is tr else 'tg', r=r, t=t, rad=rad[t], lat=lat[t], ang=ang,
                             vz=z[t]-z[t-1], vrad=rad[t]-rad[t-1]))
    return pd.DataFrame(rows)
F = pd.concat([crossing_features(tr,d0r,d1r), crossing_features(tg,d0t,d1t)], ignore_index=True)
stuck_tr = {(e,r):bool(A_tr[A_tr.r==r].iloc[e].stuck) for e in range(100) for r in (0,1)}
stuck_tg = {(e,r):bool(A_tg[A_tg.r==r].iloc[e].stuck) for e in range(20) for r in (0,1)}
# re-derive episode index for each row
idx_rows=[]
for env,D,d0,d1 in [('tr',tr,d0r,d1r),('tg',tg,d0t,d1t)]:
    for e in range(D['obs'].shape[0]):
        for r,d in ((0,d0),(1,d1)):
            z = d[e][:,2]; pre = np.cumsum(D['phases'][e,:,2+r])==0
            if ((z<0.03)&pre).any(): idx_rows.append((env,e,r))
F['stuck'] = [stuck_tr[(e,r)] if env=='tr' else stuck_tg[(e,r)] for env,e,r in idx_rows]
print(F.groupby(['env','stuck'])[['t','rad','lat','ang','vz','vrad']].mean().round(3))
print(F.groupby(['env','stuck']).size())
from sklearn.linear_model import LogisticRegression
X = F[['rad','lat','ang','vz','vrad']].values; Xs = (X-X.mean(0))/X.std(0); y = F.stuck.values
lr = LogisticRegression(C=1.0).fit(Xs,y); print('logit coefs (std units) rad,lat,ang,vz,vrad:', lr.coef_.round(2), 'acc', lr.score(Xs,y).round(3), 'base', 1-y.mean())
```