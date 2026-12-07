HYPOTHESIS: The target corrupts the carton-position sensor with a constant world-frame bias b ≈ (+0.015, +0.015, 0) m plus about 3 mm white noise per step. milk_to_eef_pos is computed from the corrupted position, so it carries R^T·(b + noise). The policy therefore aims the grasp about 2 cm off the true carton.

In both environments the best generative model for milk_to_eef_pos is R_t^T(milk_obs_t − eef_t), with residual ≈ 0.0005 m in train and target alike. So target m2e is just the normal computation applied to the corrupted carton position, and nothing else is altered. The gripper yaw varies widely (1–99 percentile −102° to +32°) and pitch reaches −46°. A gripper-frame bias R^T b is therefore orientation-dependent, and a constant correction of the m2e inputs could be inaccurate. Next I need three properties of the noise and bias. First, whether the noise is white or temporally correlated. Second, whether the bias stays constant after the carton is grasped and moved; I will check this with the carry reward, which encodes the true horizontal distance to the compartment centre once lift is saturated. Third, how the policy's actions respond to the bias entering via milk_pos versus via m2e, using counterfactual forward passes on training observations. A bias that persists during carry would mean the fix must hold for the whole episode, not just the reach.

```python
W = current_weights()
# 1) noise autocorrelation during static period
nz=[]
for e in range(20):
    o=tgo[e]; gfirst=np.where(tg['phases'][e][:,1])[0]; g0=gfirst[0] if len(gfirst) else 499
    T=min(g0,60); n=o[1:T,7:10]-true_pos[e]-np.array([0.015,0.015,0])
    nz.append(n)
ac=[np.mean([np.corrcoef(n[:-1,k],n[1:,k])[0,1] for n in nz]) for k in range(3)]
print('noise lag-1 autocorr', np.round(ac,3), 'std', np.concatenate(nz).std(0).round(4))
# 2) bias after lift: when grasped & lift saturated & not over compartment, r=0.45+0.25*(1-tanh(5 dxy)) -> dxy_true
cc=np.array([0.003,0.158])
for e in range(20):
    o=tgo[e]; r=tg['rewards'][e]; ph=tg['phases'][e]
    t=np.where((r>0.4501)&(r<0.6999)&ph[:,1])[0]
    t=t[t<499]
    if len(t)<5: continue
    dxy_true=np.arctanh(np.clip(1-(r[t]-0.45)/0.25,-0.9999,0.9999))/5
    m=o[t+1,7:9]
    dxy_obs=np.linalg.norm(m-cc,axis=1); dxy_corr=np.linalg.norm(m-np.array([0.015,0.015])-cc,axis=1)
    print(seeds[e], len(t), 'mean|dobs-dtrue|', np.abs(dxy_obs-dxy_true).mean().round(4), 'mean|dcorr-dtrue|', np.abs(dxy_corr-dxy_true).mean().round(4))
```