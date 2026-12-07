HYPOTHESIS: The target corrupts the carton-position sensor with a constant world-frame bias b ≈ (+0.015, +0.015, 0) m plus white noise (std ≈ 3 mm, lag-1 autocorrelation ≈ 0.03). milk_to_eef_pos is computed from the corrupted position, so the policy perceives the carton about 2 cm off its true location.

The noise is white: lag-1 autocorrelation is 0.03–0.06 per axis. My post-lift bias check was wrong because I assumed lift was saturated, which it rarely is in those steps, so the mismatch of 0.1–0.16 m means nothing. I will redo it with the full formula. I will compute lift from the observed carton height (z noise ±3 mm, no z bias) and the true start height, then invert the carry term to get the true horizontal distance to the compartment centre. I will compare that with the raw observation and the bias-corrected observation. A much better match for the corrected observation would show the bias persists while the carton is carried.

```python
for e in range(20):
    o=tgo[e]; r=tg['rewards'][e]; ph=tg['phases'][e]
    z0 = true_pos[e][2]
    t=np.arange(499)
    z = o[t+1,9]; lift=np.clip((z-z0)/0.15,0,1)
    sel = ph[t,1] & (lift>=0.55) & (r[t]<0.6999) & (r[t]>0.25)
    t=t[sel]
    if len(t)<5: continue
    lift=lift[sel]
    carry = (r[t]-0.25-0.2*lift)/0.25
    ok = (carry>0.01)&(carry<0.99)
    t=t[ok]; carry=carry[ok]
    if len(t)<3: continue
    dxy_true=np.arctanh(1-carry)/5
    m=o[t+1,7:9]
    dxy_obs=np.linalg.norm(m-cc,axis=1); dxy_corr=np.linalg.norm(m-np.array([0.015,0.015])-cc,axis=1)
    print(seeds[e], len(t), 'mean|dobs-dtrue|', np.abs(dxy_obs-dxy_true).mean().round(4), 'mean|dcorr-dtrue|', np.abs(dxy_corr-dxy_true).mean().round(4), 'dtrue range', dxy_true.min().round(3), dxy_true.max().round(3))
# same check on train (should be ~0 for obs)
for s in [0,2,3]:
    o=tr['obs'][s]; r=tr['rewards'][s]; ph=tr['phases'][s]; z0=0.8809
    t=np.arange(499); z=o[t+1,9]; lift=np.clip((z-z0)/0.15,0,1)
    sel=ph[t,1]&(lift>=0.55)&(r[t]<0.6999)&(r[t]>0.25); t=t[sel]; lift=lift[sel]
    carry=(r[t]-0.25-0.2*lift)/0.25; ok=(carry>0.01)&(carry<0.99); t=t[ok]; carry=carry[ok]
    if len(t): print('train',s,len(t), np.abs(np.linalg.norm(o[t+1,7:9]-cc,axis=1)-np.arctanh(1-carry)/5).mean().round(4))
```