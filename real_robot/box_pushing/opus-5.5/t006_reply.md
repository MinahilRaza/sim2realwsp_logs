HYPOTHESIS: The target controller limits the base velocity command to ±0.15 per component, half of the trained ±0.3, so the robot moves and turns at most half as fast as the policy intends. Unconfirmed; there may be other differences.

The CSV row counts match the npz lengths exactly, so the logs line up one-to-one with the target rollouts. I will now quantify each stage of the velocity path: act_vel → cmd_vel → wrapper vel_target/smoothed → sdk_sent_vel → measured lin_vel_b/ang_vel_b. I will do the same for training (vel_command → walk_cmd_vel → base_lin_vel_b), by the fraction of clipped steps, the gain (regression slope) between stages and the realised speeds. If the target stages differ only by the 0.15 clip and the realised-to-commanded ratio is otherwise similar, the limit is the main velocity difference. If the target shows another gain loss or a lag (e.g. sdk_sent updated rarely), that is a further cause.

```python
def arr(df, base, n): return np.stack([df[f'{base}[{i}]'].values for i in range(n)], -1)
rows=[]
for k,(p,c) in enumerate(zip(P,C)):
    av = arr(p,'act_vel',3); cv = arr(c,'cmd_vel',3); vt = arr(c,'wrapper_out.vel_target',3)
    vs = arr(c,'wrapper_out.vel_smoothed',3); sv = arr(c,'sdk_sent_vel',3)
    lv = arr(c,'lin_vel_b',3); w = arr(c,'ang_vel_b',3)
    clipfrac = (np.abs(av)>0.1501).mean(0)
    rows.append(dict(k=k, clip_vx=clipfrac[0], clip_vy=clipfrac[1], clip_wz=clipfrac[2],
        cv_max=np.abs(cv).max(0).round(3).tolist(), mean_abs_av=np.abs(av).mean(0).round(3).tolist(),
        mean_abs_cv=np.abs(cv).mean(0).round(3).tolist(),
        vt_eq_cv=np.abs(vt-cv).max().round(3), sv_minus_vs=np.nanmax(np.abs(sv-vs)).round(3),
        meas=[np.abs(lv[:,0]).mean().round(3), np.abs(lv[:,1]).mean().round(3), np.abs(w[:,2]).mean().round(3)]))
print(pd.DataFrame(rows).to_string())
# training
L = tr['length']
vc = tr['vel_command']; wc = tr['walk_cmd_vel']; bl = tr['base_lin_vel_b']; ba = tr['base_ang_vel_b']
m = ~np.isnan(vc[...,0])
print('train |vel_command| max', np.nanmax(np.abs(vc),axis=(0,1)), 'frac>0.15', [(np.abs(vc[...,i][m])>0.1501).mean() for i in range(3)])
print('train mean |vc|', np.nanmean(np.abs(vc),axis=(0,1)), 'mean |walk|', np.nanmean(np.abs(wc),axis=(0,1)))
print('train meas', np.nanmean(np.abs(bl[...,0])), np.nanmean(np.abs(bl[...,1])), np.nanmean(np.abs(ba[...,2])))
```