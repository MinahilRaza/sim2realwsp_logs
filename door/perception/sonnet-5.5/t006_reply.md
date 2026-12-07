HYPOTHESIS: In the target, the handle_pos observation (and so handle_to_eef_pos) carries per-step noise of about 3 mm plus a mean offset of about +1 cm along the door's x axis. The policy's handle-tracking behavior is then disrupted, which delays reaching and turning the handle and sometimes makes it fail.

My previous reply left out the HYPOTHESIS line, so the block didn't run. The earlier results are consistent with this hypothesis: handle_pos is constant before contact in training but jitters by 2.8 mm per step in the target, and the target-minus-train offset in the door frame is +0.0099 m in x, with std 3 to 4 mm. I'm now running the characterization block: is the noise white or correlated, is the +1 cm offset constant across episodes, does the noise scale with state, and do other observation fields also show noise? If the noise is white and independent per axis and the bias is constant, the fix should live in the input pathway (handle_pos and handle_to_eef weights). If other fields are also noisy, the cause is wider.

```python
T=15
d = (hp_tg - hp_tr)[:, :T]   # [20,T,3], handle static in train before contact (t<~20)
print('mean over eps&time', d.mean((0,1)).round(4))
print('per-episode mean (x):', d[:,:,0].mean(1).round(4))
print('within-episode std (x,y,z):', d.std(1).mean(0).round(4))
res = d - d.mean(1,keepdims=True)
ac = [np.mean(res[:,1:,k]*res[:,:-1,k])/np.mean(res[:,:,k]**2) for k in range(3)]
print('lag-1 autocorr of residual', np.round(ac,2))
print('residual corr between axes', np.corrcoef(res.reshape(-1,3).T).round(2))
print('ep0 x series', d[0,:,0].round(4))
dist = np.linalg.norm(f(O_tg,'handle_to_eef_pos'),axis=-1)
print('dist at t=0..', dist[:,0].round(3)[:5])
for k,s in OBS_FIELDS.items():
    a = O_tr[:,:10,s]; b = O_tg[:,:10,s]
    n_tr = np.abs(np.diff(a,2,axis=1)).mean(); n_tg = np.abs(np.diff(b,2,axis=1)).mean()
    print(f'{k:20s} 2nd-diff mean abs train {n_tr:.2e} target {n_tg:.2e} ratio {n_tg/(n_tr+1e-12):.2f}')
```