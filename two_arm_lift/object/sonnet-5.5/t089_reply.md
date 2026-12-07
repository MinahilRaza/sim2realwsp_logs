HYPOTHESIS: The target pot is scaled 1.2x, so its handles sit 2.8 cm higher and 1.4 cm farther out. The policy has almost no feedback on height relative to the handle, and its feedforward approach reaches bar height about 10 steps early while about 6 cm inward. It lands on the bar top or rim.

Run 88 found a flaw in my oracle test. The oracle added the drive to the already-clipped action, which bypasses saturation, so it overstated what any weight edit can do. A network drive acts before clipping: B delivered only 0.07 of its intended 0.42 on robot0 joint1, because joint1's pre-clip value is about +3. A realistic fix needs a much stronger pre-clip drive (about 2-3) during the approach, and it must switch off near the handle.

The recorded paths suggest a cleaner gate than the cue or a timer. In training the approach runs along a line where height above the bar ≈ inward offset (-5.7/+5.7, -3.4/+3.5, -1.9/+2.1 cm). In the target it runs about 3.4 cm below that line. So a deficit signal, inward offset minus height above the bar, should be about 0 in training, about +3.4 cm in target approaches, and 0 at the handle during grasp and hold. An upward drive proportional to that deficit would supply the missing height feedback relative to the actual handle, independent of pot size.

A tanh unit can only read linear obs features. So I will first check how well the world-frame proxies match the handle-frame values in both environments: inward ≈ ∓g2h_y and height ≈ -g2h_z. The gate is viable if the proxy deficit separates target approach states (well above about 1.5 cm) from training states (below that) at all yaws.

```python
def proxies(D, d0_, d1_, T=40):
    O_ = D['obs'][:, :T]
    out = {}
    for r, d_ in ((0,d0_),(1,d1_)):
        g2 = O_[..., 13+3*r:16+3*r]
        inward_true = (-d_[:, :T, 1]) if r==0 else d_[:, :T, 1]
        z_true = d_[:, :T, 2]
        inward_px = -g2[...,1] if r==0 else g2[...,1]
        z_px = -g2[...,2]
        out[r] = (inward_true, z_true, inward_px, z_px)
    return out
# note: d0r/d0t are per-step paths after the step? check alignment by using obs-derived values only
for env, D, a_, b_ in [('TR',tr,d0r,d1r),('TG',tg,d0t,d1t)]:
    pr = proxies(D, a_, b_)
    for r in (0,1):
        it, zt_, ip, zp = pr[r]
        defi_t = it - zt_; defi_p = ip - zp
        print(f'{env} r{r}: corr inward {np.corrcoef(it.ravel(), ip.ravel())[0,1]:.3f}, z {np.corrcoef(zt_.ravel(), zp.ravel())[0,1]:.3f};'
              f' deficit true t5-20 mean {defi_t[:,5:20].mean()*100:+.1f}cm, proxy t5-20 mean {defi_p[:,5:20].mean()*100:+.1f} '
              f'p10/p90 proxy {np.percentile(defi_p[:,5:20],10)*100:+.1f}/{np.percentile(defi_p[:,5:20],90)*100:+.1f}')
yaw_tr = np.degrees(np.arctan2(*(tr['obs'][:,0,7:9]-tr['obs'][:,0,10:12]).T[::-1]))
print('yaw-ish of handle axis (deg) range train:', np.round(np.percentile(yaw_tr,[0,50,100]),1))
```