HYPOTHESIS: In the target environment robot0's gripper opens and closes about 0.53x as fast as in training, while both arms keep the training timing of their lift (robot1's own gripper is normal). Robot0 therefore loses synchrony and is still closing when the lift begins, so the grasp slips or is off-centre.

Run 78 shows the saved edit is robust in the directions I can test offline.

**Gripper speed.** The edit beats the original at every target-gripper speed tested:

| gripper ramp rate | original on-time | edit on-time | edit late |
|---|---|---|---|
| ×1.3 of fit | 86% | 77% | 0% |
| ×1.15 | 63% | 85% | 2% |
| fitted (r = 0.111) | 16% | 80% | 12% |
| ×0.85 | 9% | 65% | 29% |
| ×0.7 | 6% | 37% | 62% |

At ×1.3 the original is better on on-time contacts (86% vs 77%), but the edit has no late contacts (original 14%).

**Initial states.** It improves every pot-position bin: the share of on-time contacts goes from 0-29% to 72-81% in every x and y bin. It also improves every yaw bin that was populated.

**Training environment.** With the training gripper, 68% of contacts would come early (the fast gripper plus the anticipation). The training success, which is reported but not required, will probably drop.

My yaw binning missed 24 episodes because of angle wrap-around. I will redo it with the yaw measured relative to each robot-facing pose, and cover the full ±60° range. I will also check that the edit does not partially close the fingers during the far approach, and characterise the early contacts in the training environment for the final report.

If all yaw bins improve and far-approach closing is unchanged, the edit is final.

```python
# yaw relative to the nominal pose, wrapped properly to (-180,180]; nominal = circular mean
ang=np.radians(yaw0); nom=np.degrees(np.arctan2(np.sin(ang).mean(),np.cos(ang).mean()))
yr=((yaw0-nom+180)%360)-180
print('relative yaw range:', yr.min().round(1), yr.max().round(1))
for lo,hi in [(-61,-30),(-30,-10),(-10,10),(10,30),(30,61)]:
    m=(yr>=lo)&(yr<hi)
    print(f'   yaw [{lo:+d},{hi:+d}) n={m.sum():3d} orig good {np.mean(co[m]=="good"):.2f} late {np.mean(co[m]=="late"):.2f} | edit good {np.mean(ce[m]=="good"):.2f} late {np.mean(ce[m]=="late"):.2f} early {np.mean(ce[m]=="early"):.2f} | train succ {tr["success"][m].mean():.2f}')
far=pre_tr_m&(d0of(obs_tr)>=0.06)
for nm,W in [('orig',W_orig),('edit',Wc)]:
    g_=sim_gripper(W,obs_tr,0.111,0.263)[0]; print(f'{nm}: far-approach modelled gap<0.07 frac {np.mean(g_[far]<0.07):.3f}, <0.06 frac {np.mean(g_[far]<0.06):.3f}')
# training env: early contacts with the training gripper: how far above
gtrn=sim_gripper(Wc,obs_tr,0.211,0.318)[0]; tc=first_below(gtrn,0.025,5); ok=(tc>=0)&(tm_tr>=0); idx=np.where(ok)[0]
dzc=obs_tr[idx,tc[ok],15]; dzo=obs_tr[idx,first_below(sim_gripper(W_orig,obs_tr,0.211,0.318)[0],0.025,5)[ok],15]
print('TRAIN env (train gripper) contact dz: orig p10/50/90', np.percentile(dzo,[10,50,90]).round(3), '| edit', np.percentile(dzc,[10,50,90]).round(3), '| frac dz<-0.012 orig/edit', np.mean(dzo<-0.012).round(2), np.mean(dzc<-0.012).round(2))
print('TARGET-gripper contact dz (train traj): orig', np.percentile(obs_tr[np.where(first_below(gso,0.025,5)>=0)[0], first_below(gso,0.025,5)[first_below(gso,0.025,5)>=0],15],[10,50,90]).round(3),
      '| edit', np.percentile(obs_tr[np.where(first_below(gse,0.025,5)>=0)[0], first_below(gse,0.025,5)[first_below(gse,0.025,5)>=0],15],[10,50,90]).round(3))
```