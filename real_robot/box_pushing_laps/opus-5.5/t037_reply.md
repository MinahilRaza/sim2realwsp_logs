HYPOTHESIS: The excess box disturbances in the target are not fast arm sweeps. Target kicks happen with slow arm joints (|qd| ≈ 0.3 rad/s vs about 1 rad/s in training kicks), the forearm not near (vs near in training), and the arm held swung left and extended (sh0 ≈ +1, el0 = -1) while the base turns. The hand or wrist is pushing a box corner during a turn-in-place/approach mode. That mode probably lasts much longer on the robot because the clipped, delayed base takes about twice as long to complete the turn the policy is waiting for.

Target kicks are as frequent or more so (median 19 vs 10 per minute) and look different from training kicks. In training, kicks come from fast forearm pushes in the circling mode (sh0 ≈ -0.27, vy saturated, near = 1, 19 N forearm force). In the target they occur in a mode with sh0 ≈ +1, el0 = -1, wz saturated, vy small and the forearm point not near. That points to hand contact. To test whether this mode is over-represented on the robot and whether it is the policy's slow-to-finish turning mode, I'll measure in both environments: the share of time in the "arm swung left and extended" mode (clipped sh0 > 0.8 and el0 < -0.8), its typical episode duration, and the share of box-moving steps spent in it. If the target spends about 2x longer per episode and a much larger share of box motion happens in this mode, the slower base is the driver. Similar occupancy would point to box/floor physics.

```python
def mode_stats(a, bmov):
    m=(a[:,3]>0.8)&(a[:,5]<-0.8)
    L,s,e=runs(m)
    return dict(occ=m.mean(), ep_med_s=np.median(L)*0.02 if len(L) else np.nan, ep_p90_s=np.percentile(L,90)*0.02 if len(L) else np.nan,
                eps_per_min=len(L)/(len(a)*0.02/60), frac_boxmov_in_mode=np.nanmean(m[bmov]) if bmov.any() else np.nan,
                wz_in_mode=np.median(a[m,2]) if m.any() else np.nan, vx_in_mode=np.median(a[m,0]) if m.any() else np.nan, vy_in_mode=np.median(a[m,1]) if m.any() else np.nan)
rows=[]
for e_ in range(100):
    n=int(T['length'][e_]); t=np.arange(n)*0.02; bs=box_speed(T['box_pose'][e_,:n,:2],t); yr=np.degrees(np.abs(yaw_rate(T['box_pose'][e_,:n,2],t)))
    rows.append(dict(env='train',**mode_stats(np.clip(T['actions'][e_,:n],-1,1),(bs>0.03)|(yr>3))))
for k in range(16):
    p=P[k]; n=len(p); t=p.t.to_numpy(); bs=box_speed(cols(p,'box_pos',3)[:,:2],t); yr=np.degrees(np.abs(yaw_rate(p.box_yaw.to_numpy(),t)))
    rows.append(dict(env='target',**mode_stats(np.clip(G['actions'][k,:n],-1,1),(bs>0.03)|(yr>3))))
ms=pd.DataFrame(rows); print(ms.groupby('env').median().round(3).to_string()); print(ms[ms.env=='target'].round(2).to_string())
```